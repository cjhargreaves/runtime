#include "options.h"

#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdlib>
#include <filesystem>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace gitm {

std::string executable_dir() {
    std::error_code ec;
#if defined(__APPLE__)
    char buf[PATH_MAX];
    std::uint32_t size = sizeof buf;
    if (_NSGetExecutablePath(buf, &size) != 0) return ".";
    const auto path = std::filesystem::weakly_canonical(buf, ec);
#else
    const auto path = std::filesystem::read_symlink("/proc/self/exe", ec);
#endif
    if (ec || path.empty()) return ".";
    return path.parent_path().string();
}

void default_connect_timeout() { ::setenv("PGCONNECT_TIMEOUT", "5", 0); }

std::string default_data_file(const std::string& name) { return executable_dir() + "/data/" + name; }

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
           "  --mode M             default (attach to an engine, exit if none), loop (the same, and print what it\n"
           "                       attached to on stdout for the loop that started it) or gpu-only (no engine;\n"
           "                       needs --gpu-source fake or dcgm; ignores --url, --aliases, --engine-config and\n"
           "                       --engine-log)\n"
           "  --url URL            full metrics URL, e.g. http://localhost:8000/metrics (default: probe the two ports above)\n"
           "  --db URL             Postgres connection string (default: $GITM_PG_URL, else the local socket as the OS user:\n"
           "                       host=/var/run/postgresql dbname=gitm)\n"
           "  --host NAME          host_name recorded on every row (default: this machine's name)\n"
           "  --aliases FILE       alias table JSON (default: the one for the detected engine, from data/ beside the binary)\n"
           "  --gpu-source S       GPU readings: none (default), fake (synthetic, for testing) or dcgm (needs a build with DCGM)\n"
           "  --gpu-fields FILE    DCGM field table JSON (default: dcgm_fields.json from data/ beside the binary)\n"
           "  --engine-config FILE JSON object of the engine's launch args (e.g. vLLM's), stored once per engine start\n"
           "                       in the server-args row (gen_ai.server.args); SGLang's own args from /get_server_info win on a clash\n"
           "  --engine-log FILE    the engine's log (e.g. vllm serve ... | tee FILE), read every tick from its end; the lines\n"
           "                       in data/<engine>_engine_log.json (vLLM: one per engine step with\n"
           "                       --enable-logging-iteration-details) become rows\n"
           "  --dcgm-host HOST     nv-hostengine for --gpu-source dcgm, HOST or HOST:PORT (default localhost)\n"
           "  --window-ms N        window length in milliseconds, at least one tick (default 1000, or one tick if longer)\n"
           "  --window-s N         the same, in seconds; pass one of the two\n"
           "  --tick-ms N          scrape interval in milliseconds (default 1000)\n"
           "  --timeout-ms N       per-scrape timeout (default: 4 x tick, at most 10000)\n"
           "  --max-queue N        batches buffered for the writer before dropping (default 1024)\n"
           "  --stats-interval-s N print loop counters to stderr every N seconds (default 60, 0 = totals at exit only)\n"
           "  --help\n";
}

std::optional<Options> parse_options(const std::vector<std::string>& args, const std::string& env_db_url,
                                     const std::string& default_host, const std::string& default_aliases,
                                     const std::string& default_gpu_fields, std::string& error) {
    Options o;
    bool aliases_given = false;
    std::string window_flag;  // whichever of --window-s / --window-ms came first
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
        if (flag == "--mode") {
            if (value != "default" && value != "loop" && value != "gpu-only") {
                error = "unknown --mode '" + value + "' (default, loop, gpu-only)";
                return std::nullopt;
            }
            o.mode = value;
        } else if (flag == "--url") o.url = value;
        else if (flag == "--db") o.db_url = value;
        else if (flag == "--host") o.host_name = value;
        else if (flag == "--aliases") {
            o.aliases_path = value;
            aliases_given = true;
        }
        else if (flag == "--gpu-fields") o.gpu_fields_path = value;
        else if (flag == "--dcgm-host") o.dcgm_host = value;
        else if (flag == "--engine-config") o.engine_config_path = value;
        else if (flag == "--engine-log") o.engine_log_path = value;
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
        else if (flag == "--window-s" || flag == "--window-ms") {
            if (!window_flag.empty() && flag != window_flag) {
                error = "--window-s and --window-ms are the same setting; pass one";
                return std::nullopt;
            }
            window_flag = flag;
            if (!number(n)) return std::nullopt;
            o.window = flag == "--window-s" ? std::chrono::milliseconds(std::chrono::seconds(n))
                                            : std::chrono::milliseconds(n);
        } else if (flag == "--tick-ms") {
            if (!number(n)) return std::nullopt;
            o.tick = std::chrono::milliseconds(n);
        } else if (flag == "--timeout-ms") {
            if (!number(n)) return std::nullopt;
            o.fetch_timeout = std::chrono::milliseconds(n);
        } else if (flag == "--max-queue") {
            if (!number(n)) return std::nullopt;
            o.max_queue = static_cast<std::size_t>(n);
        } else if (flag == "--stats-interval-s") {
            // 0 is allowed here (final totals only), unlike the other numbers.
            if (value == "0") o.stats_interval = std::chrono::seconds(0);
            else if (!number(n)) return std::nullopt;
            else o.stats_interval = std::chrono::seconds(n);
        } else {
            error = "unknown option " + flag;
            return std::nullopt;
        }
    }

    if (o.db_url.empty()) {
        error = "no database: pass --db or set GITM_PG_URL";
        return std::nullopt;
    }
    if (o.mode == "gpu-only") {
        if (o.gpu_source == "none") {
            error = "--mode gpu-only needs --gpu-source fake or dcgm";
            return std::nullopt;
        }
        // There is no engine to read, so these have nothing to say.
        if (!o.url.empty()) o.ignored.push_back("--url");
        if (aliases_given) o.ignored.push_back("--aliases");
        if (!o.engine_config_path.empty()) o.ignored.push_back("--engine-config");
        if (!o.engine_log_path.empty()) o.ignored.push_back("--engine-log");
        o.engine_config_path.clear();
        o.engine_log_path.clear();
        o.url.clear();
        o.aliases_path.clear();
    }
    // A slower tick with no window flag gets a window of one tick instead of the 1 s default being too short.
    if (window_flag.empty()) o.window = std::max(o.window, o.tick);
    if (o.window < o.tick) {
        error = "the window must be at least one tick (--tick-ms)";
        return std::nullopt;
    }
    if (o.fetch_timeout.count() == 0)
        o.fetch_timeout = std::min(o.tick * 4, std::chrono::milliseconds(10000));
    return o;
}

}  // namespace gitm
