#include "options.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>

namespace gitm {

void default_connect_timeout() { ::setenv("PGCONNECT_TIMEOUT", "5", 0); }

namespace {

bool parse_positive(const std::string& text, long long& out) {
    const char* first = text.data();
    const char* last = first + text.size();
    const auto [ptr, ec] = std::from_chars(first, last, out);
    return ec == std::errc() && ptr == last && out > 0;
}

}  // namespace

std::string usage() {
    return "usage: gitm-collector [options]\n"
           "\n"
           "Attaches to a running vLLM or SGLang metrics endpoint and streams it into Postgres.\n"
           "With no --url it tries http://localhost:8000/metrics (vLLM), then http://localhost:30000/metrics (SGLang).\n"
           "\n"
           "  --url URL            full metrics URL, e.g. http://localhost:8000/metrics (default: probe the two ports above)\n"
           "  --db URL             Postgres connection string (default: $GITM_PG_URL)\n"
           "  --host NAME          host_name recorded on every row (default: this machine's name)\n"
           "  --aliases FILE       alias table JSON (default: the one for the detected engine, from collector/data)\n"
           "  --gpu-source S       GPU readings: none (default), fake (synthetic, for testing) or dcgm (needs a build with DCGM)\n"
           "  --gpu-fields FILE    DCGM field table JSON (default: the one built from collector/data)\n"
           "  --dcgm-host HOST     nv-hostengine for --gpu-source dcgm, HOST or HOST:PORT (default localhost)\n"
           "  --window-s N         window length in seconds (default 120)\n"
           "  --tick-ms N          scrape interval in milliseconds (default 1000)\n"
           "  --timeout-ms N       per-scrape timeout (default: 4 x tick, at most 10000)\n"
           "  --max-queue N        batches buffered for the writer before dropping (default 1024)\n"
           "  --stats-interval-s N print loop counters to stderr every N seconds (default: only at exit)\n"
           "  --self-cost-interval-s N  log the collector's own CPU/memory/timings every N seconds (default 10, 0 = summary at exit only)\n"
           "  --help\n";
}

std::optional<Options> parse_options(const std::vector<std::string>& args, const std::string& env_db_url,
                                     const std::string& default_host, const std::string& default_aliases,
                                     const std::string& default_gpu_fields, std::string& error) {
    Options o;
    o.db_url = env_db_url;
    o.host_name = default_host;
    o.aliases_path = default_aliases;
    o.gpu_fields_path = default_gpu_fields;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& flag = args[i];
        if (flag == "--help" || flag == "-h") {
            o.help = true;
            return o;
        }
        if (i + 1 >= args.size()) {
            error = "missing value for " + flag;
            return std::nullopt;
        }
        const std::string& value = args[++i];

        auto number = [&](long long& out) {
            if (parse_positive(value, out)) return true;
            error = flag + " needs a positive whole number, got '" + value + "'";
            return false;
        };

        long long n = 0;
        if (flag == "--url") o.url = value;
        else if (flag == "--db") o.db_url = value;
        else if (flag == "--host") o.host_name = value;
        else if (flag == "--aliases") o.aliases_path = value;
        else if (flag == "--gpu-fields") o.gpu_fields_path = value;
        else if (flag == "--dcgm-host") o.dcgm_host = value;
        else if (flag == "--gpu-source") {
#ifdef GITM_WITH_DCGM
            if (value != "none" && value != "fake" && value != "dcgm") {
                error = "unknown --gpu-source '" + value + "' (none, fake, dcgm)";
                return std::nullopt;
            }
#else
            if (value == "dcgm") {
                error = "this build has no DCGM support; reconfigure with -DGITM_WITH_DCGM=ON";
                return std::nullopt;
            }
            if (value != "none" && value != "fake") {
                error = "unknown --gpu-source '" + value + "' (none, fake)";
                return std::nullopt;
            }
#endif
            o.gpu_source = value;
        }
        else if (flag == "--window-s") {
            if (!number(n)) return std::nullopt;
            o.window = std::chrono::seconds(n);
        } else if (flag == "--tick-ms") {
            if (!number(n)) return std::nullopt;
            o.tick = std::chrono::milliseconds(n);
        } else if (flag == "--timeout-ms") {
            if (!number(n)) return std::nullopt;
            o.fetch_timeout = std::chrono::milliseconds(n);
        } else if (flag == "--max-queue") {
            if (!number(n)) return std::nullopt;
            o.max_queue = static_cast<std::size_t>(n);
        } else if (flag == "--self-cost-interval-s") {
            // 0 is allowed here (it turns the periodic lines off), unlike the other numbers.
            if (value == "0") o.self_cost_interval = std::chrono::seconds(0);
            else if (!number(n)) return std::nullopt;
            else o.self_cost_interval = std::chrono::seconds(n);
        } else if (flag == "--stats-interval-s") {
            if (!number(n)) return std::nullopt;
            o.stats_interval = std::chrono::seconds(n);
        } else {
            error = "unknown option " + flag;
            return std::nullopt;
        }
    }

    if (o.db_url.empty()) {
        error = "no database: pass --db or set GITM_PG_URL";
        return std::nullopt;
    }
    if (o.window < o.tick) {
        error = "--window-s must be at least one tick";
        return std::nullopt;
    }
    if (o.fetch_timeout.count() == 0)
        o.fetch_timeout = std::min(o.tick * 4, std::chrono::milliseconds(10000));
    return o;
}

}  // namespace gitm
