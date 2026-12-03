#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <thread>

#include <nlohmann/json.hpp>

#include "alias_table.h"
#include "db.h"
#include "engine_detect.h"
#include "engine_log.h"
#include "fetcher.h"
#include "gpu_fields.h"
#include "gpu_source.h"
#include "host_lock.h"
#include "log_tail.h"
#ifdef GITM_WITH_DCGM
#include "dcgm_gpu_source.h"
#endif
#include "options.h"
#include "scrape_loop.h"
#include "signal_names.h"

namespace {

volatile std::sig_atomic_t g_stop = 0;

void on_signal(int) { g_stop = 1; }

std::string local_host_name() {
    char buf[256] = {};
    return ::gethostname(buf, sizeof buf - 1) == 0 ? buf : "unknown";
}

void print_stats(const char* label, const gitm::Stats& s) {
    std::fprintf(stderr,
                 "collector: %s ticks=%llu scrape_failures=%llu tick_overruns=%llu skipped_lines=%llu "
                 "batches_dropped=%llu rows_written=%llu write_errors=%llu gpu_read_failures=%llu log_read_failures=%llu "
                 "log_lines_unparsed=%llu log_lines_missed=%llu last_tick_us=%llu max_tick_us=%llu\n",
                 label, static_cast<unsigned long long>(s.ticks), static_cast<unsigned long long>(s.scrape_failures),
                 static_cast<unsigned long long>(s.tick_overruns), static_cast<unsigned long long>(s.skipped_lines),
                 static_cast<unsigned long long>(s.batches_dropped), static_cast<unsigned long long>(s.rows_written),
                 static_cast<unsigned long long>(s.write_errors), static_cast<unsigned long long>(s.gpu_read_failures),
                 static_cast<unsigned long long>(s.log_read_failures), static_cast<unsigned long long>(s.log_lines_unparsed),
                 static_cast<unsigned long long>(s.log_lines_missed),
                 static_cast<unsigned long long>(s.last_tick_us),
                 static_cast<unsigned long long>(s.max_tick_us));
}

}  // namespace

int main(int argc, char** argv) {
    gitm::default_connect_timeout();
    const char* env_db = std::getenv("GITM_PG_URL");
    std::string error;
    auto options = gitm::parse_options({argv + 1, argv + argc}, env_db && *env_db ? env_db : gitm::kDefaultDbUrl,
                                       local_host_name(), "", gitm::default_data_file("dcgm_fields.json"), error);
    if (!options) {
        std::fprintf(stderr, "gitm-collector: %s\n\n%s", error.c_str(), gitm::usage().c_str());
        return 2;
    }
    if (options->help) {
        std::fputs(gitm::usage().c_str(), stdout);
        return 0;
    }

    // The database comes first: a collector with nowhere to write should stop before it probes anything.
    const std::string db_url = options->db_url;
    // The same connection then holds the host's lock for the life of the process (see below).
    std::unique_ptr<gitm::Database> lock_conn;
    try {
        lock_conn = std::make_unique<gitm::Database>(db_url);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gitm-collector: %s\n", e.what());
        if (db_url == gitm::kDefaultDbUrl)
            std::fprintf(stderr, "gitm-collector: that was the default (%s); set GITM_PG_URL or pass --db to use another\n",
                         gitm::kDefaultDbUrl);
        return 1;
    }
    // One collector per host_name: a second one's stale-window sweep would move this one's open windows. Taken
    // before anything is probed or written, so a refused start leaves the database as it was.
    gitm::HostLock host_lock(std::move(lock_conn), options->host_name,
                             [&db_url] { return std::make_unique<gitm::Database>(db_url); });
    try {
        if (!host_lock.take(std::chrono::seconds(3))) {  // a killed predecessor's lock is freed a moment later
            std::fprintf(stderr, "gitm-collector: another collector is already running for host \"%s\"\n",
                         options->host_name.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gitm-collector: could not take the lock for host \"%s\": %s\n",
                     options->host_name.c_str(), e.what());
        return 1;
    }

    const bool gpu_only = options->mode == "gpu-only";
    const bool for_loop = options->mode == "loop";
    for (const auto& flag : options->ignored)
        std::fprintf(stderr, "gitm-collector: ignoring %s: --mode %s reads no engine\n", flag.c_str(),
                     options->mode.c_str());

    // Find the engine and read its name from the metric-family prefix. With no --url this tries the
    // vLLM then the SGLang default port on localhost. --mode gpu-only expects none and skips this.
    // A dead remote host should not be written off early, so the probe waits the larger of 4 ticks and 10 s.
    std::optional<gitm::Attachment> attachment;
    gitm::AliasTable table = gitm::AliasTable::none();
    std::optional<gitm::EngineLogTable> log_lines;  // the engine-log lines to read, with --engine-log
    std::optional<gitm::SignalNames> signal_names;  // engine-agnostic keys for the one-to-one signals
    if (!gpu_only) {
        const auto probe_timeout = std::max(options->tick * 4, std::chrono::milliseconds(10000));
        std::string attach_error;
        attachment = gitm::attach(options->url, probe_timeout, attach_error);
        if (!attachment) {
            if (for_loop) {
                std::fprintf(stderr, "gitm-collector: no engine found; tried:\n%s", attach_error.c_str());
                return 2;
            }
            std::fprintf(stderr, "gitm-collector: no engine metrics found:\n%s", attach_error.c_str());
            std::fprintf(stderr, "gitm-collector: supply the engine's metrics URL with --url, e.g. --url %s\n",
                         gitm::kProbeUrls[0]);
            return 2;
        }
        options->url = attachment->url;
        std::fprintf(stderr, "gitm-collector: found %s metrics at %s\n", gitm::engine_name(attachment->engine),
                     options->url.c_str());

        const std::string aliases_path = !options->aliases_path.empty() ? options->aliases_path
                                         : gitm::default_data_file(attachment->engine == gitm::Engine::Vllm
                                                                       ? "vllm_aliases.json"
                                                                       : "sglang_aliases.json");
        try {
            table = gitm::AliasTable::load(aliases_path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "gitm-collector: %s\n", e.what());
            return 1;
        }
        if (table.engine() != gitm::engine_name(attachment->engine)) {
            std::fprintf(stderr, "gitm-collector: %s is the '%s' alias table but the endpoint serves %s metrics\n",
                         aliases_path.c_str(), table.engine().c_str(), gitm::engine_name(attachment->engine));
            return 2;
        }

        // The engine's log table, with --engine-log only: the signal names' log sides are checked against it
        // then, and not at all without it, since no log rows are stored.
        if (!options->engine_log_path.empty()) {
            const auto lines_path = gitm::default_data_file(table.engine() + "_engine_log.json");
            if (!std::filesystem::exists(lines_path)) {
                std::fprintf(stderr, "gitm-collector: ignoring --engine-log: no %s engine-log lines (%s)\n",
                             table.engine().c_str(), lines_path.c_str());
            } else {
                try {
                    log_lines = gitm::EngineLogTable::load(lines_path);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "gitm-collector: %s\n", e.what());
                    return 1;
                }
                std::fprintf(stderr, "gitm-collector: engine log: reading %s (%zu line kinds from %s)%s\n",
                             options->engine_log_path.c_str(), log_lines->lines().size(), lines_path.c_str(),
                             std::filesystem::exists(options->engine_log_path) ? "" : "; not there yet, trying every tick");
            }
        }

        const auto names_path = gitm::default_data_file("signal_names.json");
        if (!std::filesystem::exists(names_path)) {
            std::fprintf(stderr, "gitm-collector: no %s: every signal is stored under its %s key, and no server args (no allowlist)\n", names_path.c_str(),
                         table.engine().c_str());
        } else {
            const gitm::EngineLogTable* log_ptr = log_lines ? &*log_lines : nullptr;
            try {
                signal_names = gitm::SignalNames::load(names_path, table, log_ptr);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "gitm-collector: %s\n", e.what());
                return 1;
            }
            // Every engine key that can be stored needs a name: none may reach the store under the engine's own.
            if (const auto missing = signal_names->unnamed(table, log_ptr); !missing.empty()) {
                std::string list;
                for (const auto& k : missing) list += (list.empty() ? "" : ", ") + k;
                std::fprintf(stderr, "gitm-collector: %s: no shared name for %s\n", names_path.c_str(), list.c_str());
                return 1;
            }
            std::fprintf(stderr, "gitm-collector: signal names: %zu %s signals stored under engine-agnostic keys\n",
                         signal_names->size(), table.engine().c_str());
        }
    }

    std::optional<gitm::FieldTable> gpu_fields;
    std::unique_ptr<gitm::GpuSource> gpu;
    if (options->gpu_source == "fake" || options->gpu_source == "dcgm") {
        try {
            gpu_fields = gitm::FieldTable::load(options->gpu_fields_path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "gitm-collector: %s\n", e.what());
            return 1;
        }
    }
    if (options->gpu_source == "fake") {
        gpu = std::make_unique<gitm::FakeGpuSource>(8, gpu_fields->ids(gitm::GpuEntity::Gpu),
                                                    gpu_fields->ids(gitm::GpuEntity::Link));
        std::fprintf(stderr, "gitm-collector: using the FAKE gpu source (8 synthetic devices)\n");
    }
#ifdef GITM_WITH_DCGM
    if (options->gpu_source == "dcgm") {
        auto dcgm = std::make_unique<gitm::DcgmGpuSource>(
            gpu_fields->ids(gitm::GpuEntity::Gpu), gpu_fields->ids(gitm::GpuEntity::Link), options->dcgm_host,
            std::chrono::duration_cast<std::chrono::microseconds>(options->tick).count());
        if (!dcgm->init()) {
            std::fprintf(stderr, "gitm-collector: DCGM: %s\n", dcgm->last_error().c_str());
            return 1;
        }
        std::fprintf(stderr, "gitm-collector: using DCGM: %d GPUs, %d NVLink entities\n", dcgm->device_count(),
                     dcgm->link_count());
        gpu = std::move(dcgm);
    }
#endif

    gitm::LoopConfig config;
    config.host_name = options->host_name;
    config.tick = options->tick;
    config.window = options->window;
    config.max_queued_batches = options->max_queue;
    config.self_cost = true;

    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    std::unique_ptr<gitm::Fetcher> fetcher;
    if (!gpu_only) fetcher = std::make_unique<gitm::HttpFetcher>(options->url, options->fetch_timeout);
    gitm::ScrapeLoop loop(config, table, std::move(fetcher),
                          [db_url] { return std::make_unique<gitm::Database>(db_url); }, std::move(gpu),
                          gpu_fields ? &*gpu_fields : nullptr);
    if (log_lines) loop.set_engine_log(std::make_unique<gitm::LogTail>(options->engine_log_path), *log_lines);
    if (signal_names) loop.set_signal_names(*signal_names);

    if (gpu_only) {
        std::fprintf(stderr, "gitm-collector: mode gpu-only: reading GPUs every %lld ms, %lld ms windows, host %s\n",
                     static_cast<long long>(options->tick.count()),
                     static_cast<long long>(options->window.count()),
                     options->host_name.c_str());
    } else {
        // The version comes from an endpoint next to /metrics on the same server (which one depends on the engine).
        // Probe once now and print what each endpoint said, so a new engine build's reply shape is visible.
        std::string note;
        const auto version = gitm::probe_version(attachment->engine, options->url, options->fetch_timeout, note).version;
        std::fprintf(stderr, "gitm-collector: engine version %s; endpoints tried:\n%s",
                     version.empty() ? "unknown" : version.c_str(), note.c_str());
        std::map<std::string, std::string> launch_config;
        if (!options->engine_config_path.empty()) {
            try {
                launch_config = gitm::read_engine_config(options->engine_config_path);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "gitm-collector: %s\n", e.what());
                return 1;
            }
            std::fprintf(stderr, "gitm-collector: engine config: %zu args from %s\n", launch_config.size(),
                         options->engine_config_path.c_str());
        }
        const auto engine = attachment->engine;
        const auto url = options->url;
        const auto timeout = options->fetch_timeout;
        // The file is read again on every probe (startup, a recovered scrape, an engine restart), so a launcher
        // that rewrites it before restarting the engine has its new values stored; an unreadable file keeps the
        // last good copy.
        const auto config_path = options->engine_config_path;
        loop.set_version_probe([engine, url, timeout, config_path, launch_config]() mutable -> gitm::EngineInfo {
            std::string ignored;
            auto info = gitm::probe_version(engine, url, timeout, ignored);
            if (!config_path.empty()) {
                try {
                    launch_config = gitm::read_engine_config(config_path);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "gitm-collector: %s; keeping the last good copy\n", e.what());
                }
            }
            info.config.insert(launch_config.begin(), launch_config.end());  // the engine's own answer wins
            return info;
        });

        std::fprintf(stderr, "gitm-collector: mode %s: scraping %s every %lld ms, %lld ms windows, host %s\n",
                     options->mode.c_str(), options->url.c_str(), static_cast<long long>(options->tick.count()),
                     static_cast<long long>(options->window.count()),
                     options->host_name.c_str());
        // The loop that started this collector reads which host label its rows carry from here.
        if (for_loop) {
            std::printf("%s\n", gitm::attach_announcement(options->host_name, *attachment).c_str());
            std::fflush(stdout);
        }
    }
    loop.start();

    auto next_stats = std::chrono::steady_clock::now() + options->stats_interval;
    // The lock lives on one connection, which a database restart ends while the writer reconnects without it.
    // Its own thread checks it about once a second (HostLock::poll): take it again if it is gone, wait while our own
    // old session still holds it, and stop only if another collector took it. A slow database can hold a check for
    // several timeouts; on a thread of its own it does not delay the stats, and the scrape and writer threads keep
    // running meanwhile. Only the join at shutdown waits for it.
    std::atomic<bool> lock_lost{false};
    std::atomic<bool> lock_watch_stop{false};
    std::thread lock_watch([&] {
        bool waiting_for_old_session = false;
        while (!lock_watch_stop) {
            for (int i = 0; i < 10 && !lock_watch_stop; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (lock_watch_stop) break;
            switch (host_lock.poll()) {
                case gitm::HostLock::Poll::Held:
                    break;
                case gitm::HostLock::Poll::Retaken:
                    std::fprintf(stderr, "gitm-collector: took the lock for host \"%s\" again\n",
                                 options->host_name.c_str());
                    waiting_for_old_session = false;
                    break;
                case gitm::HostLock::Poll::Waiting:
                    if (!waiting_for_old_session)
                        std::fprintf(stderr,
                                     "gitm-collector: lost the lock connection for host \"%s\"; waiting for the database "
                                     "or for our old session to release it\n",
                                     options->host_name.c_str());
                    waiting_for_old_session = true;
                    break;
                case gitm::HostLock::Poll::Lost:
                    std::fprintf(stderr, "gitm-collector: lost the lock for host \"%s\": another collector took over\n",
                                 options->host_name.c_str());
                    lock_lost = true;
                    g_stop = 1;
                    return;
            }
        }
    });
    int exit_code = 0;
    while (!g_stop) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (options->stats_interval.count() > 0 && std::chrono::steady_clock::now() >= next_stats) {
            print_stats("stats", loop.stats());
            next_stats += options->stats_interval;
        }
    }

    if (lock_lost) exit_code = 1;
    if (exit_code != 0) {
        // Another collector owns the host now: write nothing more, not even the closing batch.
        std::fprintf(stderr, "gitm-collector: stopping without writing; open windows are left for the next start's sweep\n");
        loop.abort();
    } else {
        std::fprintf(stderr, "gitm-collector: stopping, closing the open window\n");
        loop.stop();
    }
    lock_watch_stop = true;
    lock_watch.join();  // may wait out a check still talking to a slow database
    print_stats("final", loop.stats());
    return exit_code;
}
