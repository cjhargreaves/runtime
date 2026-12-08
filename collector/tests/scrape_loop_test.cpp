// End-to-end: a fake endpoint -> ScrapeLoop -> the local dev Postgres. Skipped when the
// database is not reachable, except the test that deliberately has none.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <atomic>
#include <memory>
#include <sstream>
#include <thread>

#include <nlohmann/json.hpp>

#include "db_probe.h"
#include "scrape_loop.h"
#include "signal_names.h"

using namespace std::chrono_literals;
using gitm::LoopConfig;
using gitm::ScrapeLoop;

namespace {

// Serves exposition text whose counters grow by 10 on every fetch.
class GrowingEndpoint : public gitm::Fetcher {
public:
    bool fetch(std::string& body) override {
        const int n = ++calls_;
        std::ostringstream o;
        o << "vllm:num_requests_running{engine=\"0\",model_name=\"test/model\"} " << n % 7 << "\n"
          << "vllm:prompt_tokens_total{engine=\"0\"} " << n * 10 << "\n"
          << "vllm:time_to_first_token_seconds_bucket{engine=\"0\",le=\"+Inf\"} " << n << "\n"
          << "vllm:time_to_first_token_seconds_sum{engine=\"0\"} " << n * 0.5 << "\n"
          << "vllm:time_to_first_token_seconds_count{engine=\"0\"} " << n << "\n";
        body = o.str();
        return true;
    }

private:
    std::atomic<int> calls_{0};
};

// Hands the loop engine-log lines: a few vLLM step lines on every read, numbered on.
class StepLog : public gitm::LogSource {
public:
    bool read(std::vector<std::string>& lines) override {
        for (int k = 0; k < 3; ++k)
            lines.push_back("Engine 000: Iteration(" + std::to_string(next_++) +
                            "): 0 context requests, 0 context tokens, 1 generation requests, 1 generation tokens, "
                            "iteration elapsed time: 8.00 ms, GPU KV cache usage: 0.0%");
        return true;
    }

private:
    int next_ = 0;
};

// One vLLM step line per read, numbered on.
class OneStepLog : public gitm::LogSource {
public:
    bool read(std::vector<std::string>& lines) override {
        lines.push_back("Engine 000: Iteration(" + std::to_string(next_++) +
                        "): 0 context requests, 0 context tokens, 1 generation requests, 1 generation tokens, "
                        "iteration elapsed time: 8.00 ms, GPU KV cache usage: 0.0%");
        return true;
    }

private:
    int next_ = 0;
};

// One step line per read, numbered by the fetch it follows (the loop reads the log right after a good fetch), so
// each tick's record can be told apart.
class FetchNumberedLog : public gitm::LogSource {
public:
    explicit FetchNumberedLog(std::shared_ptr<std::atomic<int>> fetches) : fetches_(std::move(fetches)) {}
    bool read(std::vector<std::string>& lines) override {
        lines.push_back("Engine 000: Iteration(" + std::to_string(fetches_->load()) +
                        "): 0 context requests, 0 context tokens, 1 generation requests, 1 generation tokens, "
                        "iteration elapsed time: 8.00 ms, GPU KV cache usage: 0.0%");
        return true;
    }

private:
    std::shared_ptr<std::atomic<int>> fetches_;
};

// Restarts quietly (only process_start_time_seconds changes) at fetch `at`, counting fetches into `count`.
class CountedRestart : public gitm::Fetcher {
public:
    CountedRestart(int at, std::shared_ptr<std::atomic<int>> count) : at_(at), count_(std::move(count)) {}
    bool fetch(std::string& body) override {
        const int n = ++*count_;
        body = "vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 1\n"
               "vllm:prompt_tokens_total{engine=\"0\"} " + std::to_string(n * 10) + "\n"
               "process_start_time_seconds " + std::string(n < at_ ? "1000" : "2000") + "\n";
        return true;
    }

private:
    int at_;
    std::shared_ptr<std::atomic<int>> count_;
};

gitm::EngineLogTable log_lines() {
    return gitm::EngineLogTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_engine_log.json");
}

gitm::AliasTable table() {
    return gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
}

LoopConfig config() {
    LoopConfig c;
    c.host_name = dbtest::kTestHost;
    c.tick = 20ms;
    c.window = 200ms;
    return c;
}

}  // namespace

TEST_CASE("the loop writes closed windows with gauges and per-window deltas") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto aliases = table();
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.start();
        std::this_thread::sleep_for(900ms);
        loop.stop();

        const auto& s = loop.stats();
        REQUIRE(s.ticks >= 10);
        REQUIRE(s.scrape_failures == 0);
        REQUIRE(s.write_errors == 0);
        REQUIRE(s.batches_dropped == 0);
        REQUIRE(s.rows_written > 0);
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host)) >= 3);

    // Every metric row belongs to a window the writer created, via the generated uuid.
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics m WHERE m." + host +
                         " AND NOT EXISTS (SELECT 1 FROM windows w WHERE w.window_id = m.window_id)") == "0");

    // Gauges arrive every tick, so a window holds many of them.
    REQUIRE(std::stoi(probe.scalar("SELECT max(c) FROM (SELECT count(*) c FROM metrics WHERE " + host +
                                   " AND key='vllm.num_requests_running' GROUP BY window_id) g")) >= 3);

    // Counter deltas: one row per window, and the sum across windows matches what the
    // endpoint's counter grew by while the loop ran (10 per fetch).
    REQUIRE(probe.scalar("SELECT max(c) FROM (SELECT count(*) c FROM metrics WHERE " + host +
                         " AND key='gen_ai.client.token.usage' GROUP BY window_id) g") == "1");
    REQUIRE(probe.scalar("SELECT bool_and(value > 0 AND attributes->>'token_type'='prompt') FROM metrics WHERE " + host +
                         " AND key='gen_ai.client.token.usage'") == "t");

    // Histogram: a bucket row with its bound, and one sum/count row.
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM metrics WHERE " + host +
                                   " AND key='gen_ai.server.time_to_first_token' AND attributes->>'le'='+Inf'")) >= 1);
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM metrics WHERE " + host +
                                   " AND key='gen_ai.server.time_to_first_token' AND sample_count IS NOT NULL")) >= 1);

    // Every window the writer opened was closed with its coverage, and nothing was lost here.
    REQUIRE(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NULL") == "0");
    REQUIRE(probe.scalar("SELECT sum(scrape_failures + batches_dropped) FROM windows WHERE " + host) == "0");
    REQUIRE(std::stoi(probe.scalar("SELECT min(ticks_taken) FROM windows WHERE " + host)) >= 1);

    // Windows are contiguous: each one ends where the next begins.
    REQUIRE(probe.scalar("SELECT count(*) FROM (SELECT window_end, lead(window_start) OVER (ORDER BY window_start) nxt "
                         "FROM windows WHERE " + host + ") t WHERE nxt IS NOT NULL AND nxt <> window_end") == "0");
    probe.clean();
}

TEST_CASE("a dead database never blocks the scrape thread; the queue bounds memory") {
    auto c = config();
    c.tick = 10ms;
    c.max_queued_batches = 3;

    const auto aliases = table();
    // A database that hangs for 150 ms before failing keeps the writer stuck, so the
    // 3-slot queue fills while the scrape thread carries on ticking every 10 ms.
    ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(), []() -> std::unique_ptr<gitm::Database> {
        std::this_thread::sleep_for(150ms);
        throw std::runtime_error("db down");
    });
    loop.start();
    std::this_thread::sleep_for(500ms);
    const auto ticks_while_writer_stuck = loop.stats().ticks.load();
    loop.stop();

    const auto& s = loop.stats();
    REQUIRE(ticks_while_writer_stuck >= 30);  // not throttled to the writer's pace (~3 batches)
    REQUIRE(s.batches_dropped > 0);           // the bounded queue shed load instead of growing
    REQUIRE(s.write_errors > 0);
    REQUIRE(s.rows_written == 0);
    REQUIRE(s.scrape_failures == 0);
}

TEST_CASE("scrape failures are counted and the loop keeps going") {
    class Flaky : public gitm::Fetcher {
    public:
        bool fetch(std::string& body) override {
            if (++n_ % 2) return false;
            body = "vllm:num_requests_running{engine=\"0\"} 1\n";
            return true;
        }
        std::string last_error() const override { return "flaky"; }

    private:
        int n_ = 0;
    };

    auto c = config();
    c.tick = 10ms;
    const auto aliases = table();
    ScrapeLoop loop(c, aliases, std::make_unique<Flaky>(),
                    []() -> std::unique_ptr<gitm::Database> { throw std::runtime_error("db down"); });
    loop.start();
    std::this_thread::sleep_for(200ms);
    loop.stop();
    REQUIRE(loop.stats().scrape_failures >= 5);
    REQUIRE(loop.stats().ticks >= 10);
}

TEST_CASE("an endpoint that answers 200 with no samples counts as a failure") {
    class Blank : public gitm::Fetcher {
    public:
        bool fetch(std::string& body) override {
            body = "<html>not metrics</html>\n";
            return true;
        }
    };
    auto c = config();
    c.tick = 10ms;
    const auto aliases = table();
    ScrapeLoop loop(c, aliases, std::make_unique<Blank>(),
                    []() -> std::unique_ptr<gitm::Database> { throw std::runtime_error("db down"); });
    loop.start();
    std::this_thread::sleep_for(100ms);
    loop.stop();
    REQUIRE(loop.stats().scrape_failures >= 3);
    REQUIRE(loop.stats().skipped_lines >= 3);
}

namespace {

// Records when each fetch starts. One chosen call stalls, like a slow endpoint would.
class TimedEndpoint : public gitm::Fetcher {
public:
    explicit TimedEndpoint(int slow_call, std::chrono::milliseconds stall) : slow_call_(slow_call), stall_(stall) {}

    bool fetch(std::string& body) override {
        starts.push_back(std::chrono::steady_clock::now());  // scrape thread only; read after stop()
        if (static_cast<int>(starts.size()) == slow_call_) std::this_thread::sleep_for(stall_);
        body = "vllm:num_requests_running{engine=\"0\"} 1\n";
        return true;
    }

    std::vector<std::chrono::steady_clock::time_point> starts;

private:
    int slow_call_;
    std::chrono::milliseconds stall_;
};

LoopConfig skip_config() {
    auto c = config();
    c.tick = 50ms;
    c.window = 60s;  // no window boundary in these tests; only the tick schedule is under test
    return c;
}

const auto no_db = []() -> std::unique_ptr<gitm::Database> { throw std::runtime_error("db not needed"); };

}  // namespace

TEST_CASE("a wall clock that jumps ahead of the loop's clock is detected once and does not stop the loop") {
    auto c = skip_config();
    c.tick = 20ms;
    c.pause_threshold = 1000ms;
    std::atomic<int> calls{0};
    c.wall_clock = [&calls]() -> gitm::TimePoint {
        // The machine "sleeps" for a minute after the first few ticks.
        const auto skew = calls.fetch_add(1) >= 12 ? 60s : 0s;
        return std::chrono::system_clock::now() + skew;
    };
    const auto aliases = table();
    ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(), no_db);
    loop.start();
    std::this_thread::sleep_for(600ms);
    loop.stop();
    REQUIRE(loop.stats().pauses_detected == 1);
    REQUIRE(loop.stats().ticks >= 10);  // the loop kept ticking after the jump
}

TEST_CASE("a steady wall clock never counts as a pause") {
    auto c = skip_config();
    c.tick = 20ms;
    const auto aliases = table();
    ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(), no_db);
    loop.start();
    std::this_thread::sleep_for(300ms);
    loop.stop();
    REQUIRE(loop.stats().pauses_detected == 0);
}

TEST_CASE("a slow tick skips the missed ticks, counts them, and does not burst to catch up") {
    // Calls start at t=0, 50, 100. The third stalls 230 ms, so the ticks due at
    // 150, 200, 250 and 300 ms have passed by the time it returns.
    auto endpoint = std::make_unique<TimedEndpoint>(3, 230ms);
    auto* timings = endpoint.get();

    const auto aliases = table();
    ScrapeLoop loop(skip_config(), aliases, std::move(endpoint), no_db);
    loop.start();
    std::this_thread::sleep_for(700ms);
    loop.stop();

    const auto& s = loop.stats();
    const auto ticks = static_cast<std::size_t>(s.ticks.load());

    REQUIRE(s.tick_overruns >= 3);  // the four due ticks were noted, allowing for scheduling jitter
    REQUIRE(s.tick_overruns <= 5);
    REQUIRE(ticks >= 8);            // it kept going afterwards...
    REQUIRE(ticks <= 12);           // ...but did not run the skipped ticks back to back (14 if none were skipped)

    // No burst: every tick starts at least ~one interval after the one before it.
    REQUIRE(timings->starts.size() > ticks);  // stop() makes one extra fetch to close the window
    for (std::size_t i = 1; i < ticks; ++i)
        REQUIRE(timings->starts[i] - timings->starts[i - 1] >= 40ms);

    // The stalled call itself is the one long gap.
    REQUIRE(timings->starts[3] - timings->starts[2] >= 230ms);
}

TEST_CASE("a loop that keeps up reports no overruns") {
    auto endpoint = std::make_unique<TimedEndpoint>(-1, 0ms);  // never stalls
    const auto aliases = table();
    ScrapeLoop loop(skip_config(), aliases, std::move(endpoint), no_db);
    loop.start();
    std::this_thread::sleep_for(300ms);
    loop.stop();

    REQUIRE(loop.stats().ticks >= 5);
    REQUIRE(loop.stats().tick_overruns == 0);
}

namespace {

// Stalls call 3 (like a slow endpoint) and fails calls 6 and 7 (like a refused scrape).
class ScriptedEndpoint : public gitm::Fetcher {
public:
    bool fetch(std::string& body) override {
        const int n = ++calls_;
        if (n == 3) std::this_thread::sleep_for(230ms);
        if (n == 6 || n == 7) return false;
        body = "vllm:num_requests_running{engine=\"0\"} 1\n";
        return true;
    }

private:
    int calls_ = 0;
};

}  // namespace

TEST_CASE("skips and failures from the loop are recorded per window in the database") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    auto c = config();
    c.tick = 50ms;
    c.window = 400ms;
    const auto aliases = table();
    {
        ScrapeLoop loop(c, aliases, std::make_unique<ScriptedEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.start();
        std::this_thread::sleep_for(1200ms);
        loop.stop();
        REQUIRE(loop.stats().write_errors == 0);
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    auto total = [&](const std::string& column) {
        return std::stod(probe.scalar("SELECT coalesce(sum(" + column + "),0) FROM windows WHERE " + host));
    };
    REQUIRE(total("scrape_failures") == 2);
    REQUIRE(total("ticks_skipped") >= 3);  // the stall at call 3 passed four deadlines
    REQUIRE(total("ticks_skipped") <= 5);
    REQUIRE(total("ticks_taken") > 0);
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host)) >= 2);
    probe.clean();
}

TEST_CASE("GPU rows from the fake source land in the database with their device ids and window deltas") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto aliases = table();
    const auto fields = gitm::FieldTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "dcgm_fields.json");
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); },
                        std::make_unique<gitm::FakeGpuSource>(8, fields.ids(gitm::GpuEntity::Gpu),
                                                              fields.ids(gitm::GpuEntity::Link)),
                        &fields);
        loop.start();
        std::this_thread::sleep_for(700ms);
        loop.stop();
        REQUIRE(loop.stats().gpu_read_failures == 0);
        REQUIRE(loop.stats().write_errors == 0);
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(probe.scalar("SELECT count(DISTINCT device_id) FROM metrics WHERE " + host +
                         " AND key='hw.gpu.utilization'") == "8");
    REQUIRE(probe.scalar("SELECT count(DISTINCT key) FROM metrics WHERE " + host +
                         " AND key IN ('hw.gpu.graphics_engine.active','hw.gpu.sm.active','hw.gpu.tensor_pipe.active',"
                         "'hw.gpu.dram.active')") == "4");
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND key='hw.gpu.sm.occupancy'") == "0");

    // The counter that moves shows up as a positive per-window delta, one row per device.
    REQUIRE(probe.scalar("SELECT bool_and(value > 0) FROM metrics WHERE " + host +
                         " AND key='hw.gpu.throttle.time' AND attributes->>'hw.gpu.throttle.reason'='sw_power_cap'") == "t");
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics m WHERE m." + host +
                         " AND key='hw.gpu.throttle.time' AND attributes->>'hw.gpu.throttle.reason'='sw_power_cap' GROUP BY window_id "
                         "ORDER BY 1 LIMIT 1") == "8");

    // NVLink: one total per device (8 series), tx and rx, with no link.
    REQUIRE(probe.scalar("SELECT count(DISTINCT device_id) FROM metrics WHERE " + host +
                         " AND key='hw.gpu.nvlink.throughput' AND attributes->>'network.io.direction'='transmit' AND link_id IS NULL") == "8");
    REQUIRE(probe.scalar("SELECT count(DISTINCT device_id) FROM metrics WHERE " + host +
                         " AND key='hw.gpu.nvlink.throughput' AND attributes->>'network.io.direction'='receive' AND link_id IS NULL") == "8");
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND key LIKE 'hw.gpu.nvlink.%' AND link_id IS NOT NULL") == "0");

    // GPU rows share the vLLM rows' windows.
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics m WHERE m." + host + " AND key LIKE 'hw.gpu.%'"
                         " AND NOT EXISTS (SELECT 1 FROM windows w WHERE w.window_id = m.window_id)") == "0");
    probe.clean();
}

TEST_CASE("the loop closes a window an earlier run left open, and not its own") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    std::string stale;
    {
        gitm::Database db(dbtest::conninfo());
        const auto base = std::chrono::system_clock::now() - 1h;
        stale = db.open_window(dbtest::kTestHost, base, base + 120s);  // an earlier process was killed here
    }

    const auto aliases = table();
    ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                    [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
    loop.start();
    std::this_thread::sleep_for(500ms);
    REQUIRE(loop.stats().stale_windows_closed == 1);
    REQUIRE(probe.scalar("SELECT extract(epoch FROM window_end-window_start)::int FROM windows WHERE window_id='" +
                         stale + "'") == "0");
    loop.stop();

    // The loop's own windows were closed normally, with coverage; only the stale one has none.
    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NULL") == "1");
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NOT NULL")) >= 1);
    probe.clean();
}

TEST_CASE("every window the loop writes says which model, engine and version it came from") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto aliases = table();
    const auto names = gitm::SignalNames::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "signal_names.json", aliases);
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.set_version_probe([] {
            return gitm::EngineInfo{"9.9.9", {{"vllm.parallel.tensor_parallel_size", "8"}, {"vllm.model.hf_token", "x"}}};
        });
        loop.set_signal_names(names);
        loop.start();
        std::this_thread::sleep_for(700ms);
        loop.stop();
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host)) >= 2);
    REQUIRE(probe.scalar("SELECT count(*) FROM windows WHERE " + host +
                         " AND (model_name IS DISTINCT FROM 'test/model' OR engine_name IS DISTINCT FROM 'vllm'"
                         " OR engine_version IS DISTINCT FROM '9.9.9')") == "0");
    // The engine's config lands once, as one row with its allowed args as attributes.
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND key='gen_ai.server.args'") == "1");
    REQUIRE(probe.scalar("SELECT attributes->>'parallel.tensor_parallel_size' FROM metrics WHERE " + host +
                         " AND key='gen_ai.server.args'") == "8");
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND attributes ? 'model.hf_token'") == "0");
    probe.clean();
}

TEST_CASE("each closed window stores the loop's own cost over its ticks") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    auto c = config();
    c.self_cost = true;
    const auto aliases = table();
    {
        ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.start();
        std::this_thread::sleep_for(700ms);
        loop.stop();
        REQUIRE(loop.stats().write_errors == 0);
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NOT NULL")) >= 2);
    // Every closed window has its own cost; an open one would have NULL.
    REQUIRE(probe.scalar("SELECT bool_and(self_tick_ms_mean IS NOT NULL) FROM windows WHERE " + host +
                         " AND ticks_expected IS NOT NULL") == "t");
    REQUIRE(probe.scalar("SELECT bool_and(self_tick_ms_mean > 0 AND self_tick_ms_max >= self_tick_ms_mean"
                         " AND self_rss_bytes_max > 1000000 AND self_rss_bytes_max >= self_rss_bytes_last"
                         " AND self_threads_max >= 2 AND self_cpu_percent_max >= self_cpu_percent_mean"
                         " AND self_prom_scrape_ms_mean >= 0 AND self_merge_ms_mean >= 0 AND self_emit_ms_mean >= 0)"
                         " FROM windows WHERE " + host + " AND ticks_expected IS NOT NULL") == "t");
    probe.clean();
}

TEST_CASE("without self_cost the windows close with their self-cost columns NULL") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto aliases = table();
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.start();
        std::this_thread::sleep_for(500ms);
        loop.stop();
    }
    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NOT NULL")) >= 1);
    REQUIRE(probe.scalar("SELECT bool_and(self_tick_ms_mean IS NULL AND self_rss_bytes_max IS NULL) FROM windows WHERE " +
                         host) == "t");
    probe.clean();
}

TEST_CASE("a batch lost to a write error is counted in its window's coverage, and the window still knows its source") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto aliases = table();
    std::atomic<int> connects{0};
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                        [&]() -> std::unique_ptr<gitm::Database> {
                            if (connects++ == 0) throw std::runtime_error("db down");  // the first batch is lost
                            return std::make_unique<gitm::Database>(dbtest::conninfo());
                        });
        loop.start();
        std::this_thread::sleep_for(900ms);
        loop.stop();
        REQUIRE(loop.stats().write_errors == 1);
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    const std::string first = "SELECT %s FROM windows WHERE " + host + " ORDER BY window_start LIMIT 1";
    const auto first_window = [&](const char* column) {
        std::string sql = first;
        sql.replace(sql.find("%s"), 2, column);
        return probe.scalar(sql);
    };
    // The window that lost a batch says so, and got its source from a later batch.
    REQUIRE(first_window("batches_dropped") == "1");
    REQUIRE(first_window("model_name") == "test/model");
    // Nothing else was lost.
    REQUIRE(probe.scalar("SELECT sum(batches_dropped) FROM windows WHERE " + host) == "1");
    probe.clean();
}

TEST_CASE("a full queue never sheds a closing batch, so every window still closes") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    auto c = config();
    c.max_queued_batches = 2;
    const auto aliases = table();
    std::atomic<bool> gate{false};
    {
        // The writer is stuck until the gate opens, so the 2-slot queue fills and ordinary batches
        // are shed while several windows come and go.
        ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(), [&]() -> std::unique_ptr<gitm::Database> {
            while (!gate) std::this_thread::sleep_for(5ms);
            return std::make_unique<gitm::Database>(dbtest::conninfo());
        });
        loop.start();
        std::this_thread::sleep_for(700ms);
        std::thread release([&] {
            std::this_thread::sleep_for(100ms);
            gate = true;
        });
        loop.stop();
        release.join();
        REQUIRE(loop.stats().batches_dropped > 0);
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host)) >= 3);
    REQUIRE(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NULL") == "0");
    probe.clean();
}

namespace {

// Growing counters, but the wall clock steps ahead during one chosen fetch: a suspend or an NTP
// step that lands inside the request, after the tick's first clock check.
class StepDuringFetch : public GrowingEndpoint {
public:
    StepDuringFetch(int at, std::atomic<long>& skew_s) : at_(at), skew_s_(skew_s) {}
    bool fetch(std::string& body) override {
        if (++n_ == at_) skew_s_ = 600;
        return GrowingEndpoint::fetch(body);
    }

private:
    int at_;
    std::atomic<long>& skew_s_;
    int n_ = 0;
};

// Normally instant; once `slow` is set, every fetch takes 300 ms.
class Slowable : public GrowingEndpoint {
public:
    std::atomic<bool> slow{false};
    bool fetch(std::string& body) override {
        if (slow) std::this_thread::sleep_for(300ms);
        return GrowingEndpoint::fetch(body);
    }
};

}  // namespace

TEST_CASE("a clock step during the fetch closes the window at its last good tick instead of stretching it") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    auto c = config();
    c.pause_threshold = 100ms;
    std::atomic<long> skew_s{0};
    c.wall_clock = [&skew_s] { return std::chrono::system_clock::now() + std::chrono::seconds(skew_s.load()); };
    const auto aliases = table();
    {
        ScrapeLoop loop(c, aliases, std::make_unique<StepDuringFetch>(8, skew_s),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.start();
        std::this_thread::sleep_for(900ms);
        loop.stop();
        REQUIRE(loop.stats().pauses_detected == 1);  // found at the step itself, and not counted twice
    }

    // No window spans the ten-minute step: the old one was closed at its last good tick.
    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(std::stod(probe.scalar("SELECT max(extract(epoch FROM window_end - window_start)) FROM windows WHERE " + host)) < 5.0);
    probe.clean();
}

TEST_CASE("the last window ends after the final reads, not before them") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto aliases = table();
    auto endpoint = std::make_unique<Slowable>();
    auto* slow = endpoint.get();
    double before = 0;
    {
        ScrapeLoop loop(config(), aliases, std::move(endpoint),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.start();
        std::this_thread::sleep_for(500ms);
        slow->slow = true;
        before = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        loop.stop();
    }
    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    const double last_end = std::stod(probe.scalar("SELECT extract(epoch FROM max(window_end)) FROM windows WHERE " + host));
    REQUIRE(last_end >= before + 0.25);  // the final fetch took 300 ms and the window includes it
    probe.clean();
}

namespace {

// Counters grow, then drop to near zero at one chosen fetch: an engine restart between two scrapes.
class RestartsAt : public gitm::Fetcher {
public:
    explicit RestartsAt(int at) : at_(at) {}
    bool fetch(std::string& body) override {
        const int n = ++calls_;
        const int since = n < at_ ? n : n - at_ + 1;
        body = "vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 1\n"
               "vllm:prompt_tokens_total{engine=\"0\"} " + std::to_string(since * 10) + "\n";
        return true;
    }

private:
    int at_;
    std::atomic<int> calls_{0};
};

// An engine that restarts between two scrapes without a failed one or a counter going down: only its
// process start time (process_start_time_seconds) changes, at fetch `at`.
class RestartsQuietlyAt : public gitm::Fetcher {
public:
    explicit RestartsQuietlyAt(int at) : at_(at) {}
    bool fetch(std::string& body) override {
        const int n = ++calls_;
        body = "vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 1\n"
               "vllm:prompt_tokens_total{engine=\"0\"} " + std::to_string(n * 10) + "\n"
               "process_start_time_seconds " + std::string(n < at_ ? "1000" : "2000") + "\n";
        return true;
    }

private:
    int at_;
    std::atomic<int> calls_{0};
};

}  // namespace

TEST_CASE("an engine restart is counted once and the loop keeps going") {
    auto c = skip_config();
    c.tick = 20ms;
    const auto aliases = table();
    ScrapeLoop loop(c, aliases, std::make_unique<RestartsAt>(8), no_db);
    loop.start();
    std::this_thread::sleep_for(500ms);
    loop.stop();
    REQUIRE(loop.stats().counter_resets_detected == 1);
    REQUIRE(loop.stats().pauses_detected == 0);
    REQUIRE(loop.stats().ticks >= 10);
}

TEST_CASE("a closing batch lost during an outage is retried, so every window closes with its deltas") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto aliases = table();
    std::atomic<bool> down{true};
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(), [&]() -> std::unique_ptr<gitm::Database> {
            if (down) throw std::runtime_error("db down");
            return std::make_unique<gitm::Database>(dbtest::conninfo());
        });
        loop.start();
        std::this_thread::sleep_for(900ms);  // several 200 ms windows close while the database is down
        down = false;
        std::this_thread::sleep_for(400ms);
        loop.stop();
        REQUIRE(loop.stats().write_errors > 0);
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host)) >= 4);
    // Every window ended with coverage; none was left open by the outage.
    REQUIRE(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NULL") == "0");
    // The first window closed while the database was down, and still has its counter delta.
    REQUIRE(std::stoi(probe.scalar(
                "SELECT count(*) FROM metrics WHERE window_id = (SELECT window_id FROM windows WHERE " + host +
                " ORDER BY window_start LIMIT 1) AND key = 'gen_ai.client.token.usage'")) >= 1);
    // A retry never inserted anything twice.
    REQUIRE(probe.scalar("SELECT count(*) FROM (SELECT 1 FROM metrics WHERE " + host +
                         " GROUP BY window_id, key, sample_ts, attributes::text HAVING count(*) > 1) t") == "0");
    probe.clean();
}

TEST_CASE("a closing batch that fails on a live connection is dropped, not parked behind every later batch") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    // Rejects the first window's close (its coverage update) and nothing else, so the connection
    // stays healthy and a retry would fail the same way.
    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    const std::string fn = "reject_first_close_" + std::to_string(::getpid());
    probe.run("CREATE FUNCTION " + fn + "() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
              "IF OLD.window_id = (SELECT window_id FROM windows WHERE " + host + " ORDER BY window_start LIMIT 1) "
              "THEN RAISE EXCEPTION 'rejected'; END IF; RETURN NEW; END $$");
    probe.run("CREATE TRIGGER " + fn + " BEFORE UPDATE ON windows FOR EACH ROW WHEN (NEW." + host +
              " AND OLD.ticks_expected IS NULL AND NEW.ticks_expected IS NOT NULL) EXECUTE FUNCTION " +
              fn + "()");

    const auto aliases = table();
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.start();
        std::this_thread::sleep_for(1200ms);  // several 200 ms windows close
        loop.stop();
        REQUIRE(loop.stats().write_errors == 1);   // failed once, never retried
        REQUIRE(loop.stats().batches_dropped >= 1);
    }
    probe.run("DROP TRIGGER " + fn + " ON windows");
    probe.run("DROP FUNCTION " + fn + "()");

    // The rejected window stays open; every later one closed with coverage.
    REQUIRE(probe.scalar("SELECT ticks_expected IS NULL FROM windows WHERE " + host +
                         " ORDER BY window_start LIMIT 1") == "t");
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NOT NULL")) >= 3);
    probe.clean();
}

TEST_CASE("the stale sweep runs on every new connection and spares the loop's own open window") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    // The loop's connections carry a name of their own so the test can cut exactly them.
    const std::string app = "sweep-test-" + std::to_string(::getpid());
    std::string info = dbtest::conninfo();
    info += info.find("://") != std::string::npos ? (info.find('?') == std::string::npos ? "?" : "&") : " ";
    info += "application_name=" + app;

    const auto aliases = table();
    std::string stale;
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                        [&] { return std::make_unique<gitm::Database>(info); });
        loop.start();
        std::this_thread::sleep_for(500ms);
        REQUIRE(loop.stats().stale_windows_closed == 0);  // the first connection found nothing stale

        // A window an earlier process left open, then the loop's connection is cut: the next write
        // fails, the writer reconnects, and the new connection sweeps.
        {
            gitm::Database db(dbtest::conninfo());
            const auto base = std::chrono::system_clock::now() - 1h;
            stale = db.open_window(dbtest::kTestHost, base, base + 120s);
        }
        probe.run("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE application_name = '" + app + "'");
        std::this_thread::sleep_for(700ms);
        // Exactly the stale window: the loop's own open window was excluded.
        REQUIRE(loop.stats().stale_windows_closed == 1);
        loop.stop();
    }
    REQUIRE(probe.scalar("SELECT extract(epoch FROM window_end-window_start)::int FROM windows WHERE window_id='" +
                         stale + "'") == "0");
    probe.clean();
}

TEST_CASE("shutdown with the database down is bounded by the closing batches, not every queued batch") {
    auto c = config();
    c.tick = 10ms;
    c.window = 100s;  // no window closes before stop(), so the queue holds gauge batches only

    const auto aliases = table();
    ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(), []() -> std::unique_ptr<gitm::Database> {
        std::this_thread::sleep_for(150ms);  // a connect attempt that takes a while, then fails
        throw std::runtime_error("db down");
    });
    loop.start();
    std::this_thread::sleep_for(500ms);  // dozens of batches pile up behind the stuck writer
    const auto t0 = std::chrono::steady_clock::now();
    loop.stop();
    const auto took = std::chrono::steady_clock::now() - t0;

    // One attempt per closing batch (plus the final retry), not 150 ms for each of the ~45 queued batches.
    REQUIRE(took < 2s);
    REQUIRE(loop.stats().rows_written == 0);
}

namespace {

// A GPU source whose reads fail until reconnect() succeeds, like a client of a host engine that restarted.
struct RestartedHostEngine : gitm::GpuSource {
    explicit RestartedHostEngine(const std::vector<std::uint32_t>& fields, bool can_reconnect)
        : inner(2, fields), can_reconnect(can_reconnect) {}
    bool read(std::vector<gitm::GpuReading>& out) override { return !broken && inner.read(out); }
    std::string last_error() const override { return "connection not valid"; }
    bool reconnect() override {
        ++reconnects;
        if (!can_reconnect) return false;
        broken = false;
        return true;
    }
    gitm::FakeGpuSource inner;
    bool can_reconnect;
    std::atomic<bool> broken{true};
    std::atomic<int> reconnects{0};
};

}  // namespace

TEST_CASE("a GPU source that lost its connection is reconnected, and its reads resume") {
    const auto aliases = table();
    const auto fields = gitm::FieldTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "dcgm_fields.json");
    auto source = std::make_unique<RestartedHostEngine>(fields.ids(gitm::GpuEntity::Gpu), true);
    auto* gpu = source.get();
    ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                    []() -> std::unique_ptr<gitm::Database> { throw std::runtime_error("no database here"); },
                    std::move(source), &fields);
    loop.start();
    std::this_thread::sleep_for(500ms);
    loop.stop();
    REQUIRE(gpu->reconnects == 1);                     // asked once, on the first failed read
    REQUIRE(loop.stats().gpu_read_failures == 1);      // every later read worked
}

TEST_CASE("a GPU source that cannot reconnect is retried on an interval, not on every tick") {
    const auto aliases = table();
    const auto fields = gitm::FieldTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "dcgm_fields.json");
    auto source = std::make_unique<RestartedHostEngine>(fields.ids(gitm::GpuEntity::Gpu), false);
    auto* gpu = source.get();
    auto c = config();
    c.gpu_reconnect_interval = 200ms;
    ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(),
                    []() -> std::unique_ptr<gitm::Database> { throw std::runtime_error("no database here"); },
                    std::move(source), &fields);
    loop.start();
    std::this_thread::sleep_for(700ms);
    loop.stop();
    REQUIRE(loop.stats().gpu_read_failures >= 20);     // a failure on every tick (20 ms)
    REQUIRE(gpu->reconnects >= 2);
    REQUIRE(gpu->reconnects <= 5);                     // about one per 200 ms, not one per tick
}

namespace {

// Commits a closing batch's rows and then fails as if the connection died before the reply: the case
// where a retry must not insert the same rows again.
struct CommitThenLoseConnection : gitm::Database {
    CommitThenLoseConnection(const std::string& conninfo, std::shared_ptr<std::atomic<int>> lies)
        : gitm::Database(conninfo), lies_(std::move(lies)) {}
    void insert_metrics(const std::vector<gitm::MetricRow>& rows) override {
        gitm::Database::insert_metrics(rows);
        const bool closing = std::any_of(rows.begin(), rows.end(), [](const auto& r) { return r.key == "gen_ai.client.token.usage"; });
        if (closing && lies_->fetch_add(1) == 0) {
            lost_ = true;
            throw std::runtime_error("connection lost after the commit");
        }
    }
    bool connected() const override { return !lost_ && gitm::Database::connected(); }

private:
    std::shared_ptr<std::atomic<int>> lies_;
    bool lost_ = false;
};

}  // namespace

TEST_CASE("a closing batch whose insert committed before the connection was lost is not inserted again") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto aliases = table();
    const auto lies = std::make_shared<std::atomic<int>>(0);
    {
        ScrapeLoop loop(config(), aliases, std::make_unique<GrowingEndpoint>(),
                        [&] { return std::make_unique<CommitThenLoseConnection>(dbtest::conninfo(), lies); });
        loop.start();
        std::this_thread::sleep_for(900ms);
        loop.stop();
        REQUIRE(loop.stats().write_errors == 1);
    }
    REQUIRE(*lies >= 1);

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    // Every window closed, and no row exists twice, the committed one included.
    REQUIRE(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NULL") == "0");
    REQUIRE(probe.scalar("SELECT count(*) FROM (SELECT 1 FROM metrics WHERE " + host +
                         " GROUP BY window_id, key, device_id, link_id, sample_ts, attributes::text HAVING count(*) > 1) t") == "0");
    REQUIRE(probe.scalar("SELECT count(*) FROM windows WHERE " + host) ==
            probe.scalar("SELECT count(DISTINCT window_start) FROM windows WHERE " + host));
    probe.clean();
}

TEST_CASE("with no engine the loop writes GPU-only windows, and a failed GPU read is the tick's failure") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    const auto none = gitm::AliasTable::none();
    const auto fields = gitm::FieldTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "dcgm_fields.json");
    auto source = std::make_unique<RestartedHostEngine>(fields.ids(gitm::GpuEntity::Gpu), true);
    {
        ScrapeLoop loop(config(), none, nullptr, [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); },
                        std::move(source), &fields);
        loop.start();
        std::this_thread::sleep_for(700ms);
        loop.stop();
        REQUIRE(loop.stats().gpu_read_failures == 1);  // the first read, before the reconnect
        REQUIRE(loop.stats().scrape_failures == 1);    // counted as the tick's failure too
        REQUIRE(loop.stats().write_errors == 0);
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NOT NULL")) >= 2);
    REQUIRE(probe.scalar("SELECT bool_and(engine_name IS NULL AND model_name IS NULL AND engine_version IS NULL) "
                         "FROM windows WHERE " + host) == "t");
    REQUIRE(probe.scalar("SELECT count(DISTINCT device_id) FROM metrics WHERE " + host +
                         " AND key='hw.gpu.utilization'") == "2");
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND key NOT LIKE 'hw.%'") == "0");  // nothing from an engine
    REQUIRE(std::stoi(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND key='hw.gpu.throttle.time'")) > 0);
    probe.clean();
}

TEST_CASE("abort writes nothing more: no closing batch, no reconnects, and the open window is left open") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();
    std::atomic<int> connects{0};
    std::atomic<std::uint64_t> rows_at_abort{0};
    {
        const auto aliases = table();
        auto c = config();
        c.window = 10s;  // still the first window when aborted
        ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(), [&connects] {
            ++connects;
            return std::make_unique<gitm::Database>(dbtest::conninfo());
        });
        loop.start();
        std::this_thread::sleep_for(400ms);  // inside the first window
        loop.abort();
        rows_at_abort = loop.stats().rows_written.load();
        const int connects_at_abort = connects;
        std::this_thread::sleep_for(200ms);
        REQUIRE(connects == connects_at_abort);
        REQUIRE(loop.stats().rows_written == rows_at_abort);
    }
    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    // stop() would have closed it with its coverage; abort leaves it for the next start's sweep.
    REQUIRE(probe.scalar("SELECT count(*) FROM windows WHERE " + host + " AND ticks_expected IS NULL") == "1");
    probe.clean();
}

TEST_CASE("abort stops a writer that keeps failing from reconnecting") {
    auto c = config();
    c.tick = 10ms;
    std::atomic<int> connects{0};
    const auto aliases = table();
    ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(), [&connects]() -> std::unique_ptr<gitm::Database> {
        ++connects;
        throw std::runtime_error("db down");
    });
    loop.start();
    std::this_thread::sleep_for(200ms);
    loop.abort();
    const int at_abort = connects;
    REQUIRE(at_abort > 0);
    std::this_thread::sleep_for(200ms);
    REQUIRE(connects == at_abort);
}

TEST_CASE("engine-log steps land in the window open when they were read, and their read cost is stored") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    auto c = config();
    c.self_cost = true;
    const auto aliases = table();
    const auto lines = log_lines();
    std::uint64_t ticks = 0;
    {
        ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.set_engine_log(std::make_unique<StepLog>(), lines);
        loop.start();
        std::this_thread::sleep_for(700ms);
        loop.stop();
        REQUIRE(loop.stats().write_errors == 0);
        REQUIRE(loop.stats().log_lines_missed == 0);
        REQUIRE(loop.stats().log_lines_unparsed == 0);
        ticks = loop.stats().ticks;
    }

    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    const auto steps = std::stoull(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND key='vllm.step.decode'"));
    REQUIRE(steps >= 3 * ticks);  // three per good tick, plus the final read at stop
    // Every step row sits inside its window, numbered without gaps.
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics m JOIN windows w USING (window_id) WHERE m." + host +
                         " AND m.key='vllm.step.decode' AND (m.sample_ts < w.window_start OR"
                         " m.sample_ts > coalesce(w.window_end, w.window_start + interval '1 hour'))") == "0");
    REQUIRE(probe.scalar("SELECT max((attributes->>'iteration')::int) + 1 = count(*) FROM metrics WHERE " + host +
                         " AND key='vllm.step.decode'") == "t");
    // Decode-only steps: no prefill rows.
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND key='vllm.step.prefill'") == "0");
    // The log stage's cost is on every closed window.
    REQUIRE(probe.scalar("SELECT bool_and(self_log_read_ms_mean IS NOT NULL AND self_log_read_ms_mean >= 0)"
                         " FROM windows WHERE " + host + " AND ticks_expected IS NOT NULL") == "t");
    probe.clean();
}

TEST_CASE("without an engine log the log stage costs nothing") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    auto c = config();
    c.self_cost = true;
    const auto aliases = table();
    {
        ScrapeLoop loop(c, aliases, std::make_unique<GrowingEndpoint>(),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.start();
        std::this_thread::sleep_for(500ms);
        loop.stop();
    }
    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(probe.scalar("SELECT bool_and(self_log_read_ms_mean = 0) FROM windows WHERE " + host +
                         " AND ticks_expected IS NOT NULL") == "t");
    REQUIRE(probe.scalar("SELECT count(*) FROM metrics WHERE " + host + " AND key='vllm.step.decode'") == "0");
    probe.clean();
}

TEST_CASE("a restart seen only in the engine's start time makes the loop ask for its version and config again") {
    auto c = skip_config();
    c.tick = 20ms;
    const auto aliases = table();
    ScrapeLoop loop(c, aliases, std::make_unique<RestartsQuietlyAt>(8), no_db);
    auto probes = std::make_shared<std::atomic<int>>(0);
    loop.set_version_probe([probes] {
        ++*probes;
        return gitm::EngineInfo{"0.31.0", {}};
    });
    loop.start();
    std::this_thread::sleep_for(500ms);
    loop.stop();
    REQUIRE(loop.stats().ticks >= 10);
    REQUIRE(loop.stats().counter_resets_detected == 1);  // nothing went down, but the start time changed
    REQUIRE(probes->load() == 2);                       // at startup, and once after the restart
}

TEST_CASE("log lines read on the tick an engine restart is seen are not stored under the new engine") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    auto c = config();
    const auto aliases = table();
    const auto lines = log_lines();
    {
        ScrapeLoop loop(c, aliases, std::make_unique<RestartsQuietlyAt>(8),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.set_engine_log(std::make_unique<OneStepLog>(), lines);
        loop.start();
        std::this_thread::sleep_for(500ms);
        loop.stop();
        REQUIRE(loop.stats().counter_resets_detected == 1);
        REQUIRE(loop.stats().write_errors == 0);
    }

    // Reads are numbered without gaps, so the one read on the restart tick is the only missing iteration.
    const std::string host = "host_name='" + dbtest::kTestHost + "'";
    REQUIRE(probe.scalar("SELECT max((attributes->>'iteration')::int) + 1 - count(*) FROM metrics WHERE " + host +
                         " AND key='vllm.step.decode'") == "1");
    probe.clean();
}

TEST_CASE("the restart tick's log record is dropped and the next tick's lands in the new window") {
    dbtest::Probe probe;
    if (!probe.ok()) SKIP("local Postgres not reachable");
    probe.clean();

    auto c = config();
    const auto aliases = table();
    const auto lines = log_lines();
    auto fetches = std::make_shared<std::atomic<int>>(0);
    {
        // The restart is seen on a successful scrape: fetch 8. Its record is iteration 8, the next tick's is 9.
        ScrapeLoop loop(c, aliases, std::make_unique<CountedRestart>(8, fetches),
                        [] { return std::make_unique<gitm::Database>(dbtest::conninfo()); });
        loop.set_engine_log(std::make_unique<FetchNumberedLog>(fetches), lines);
        loop.start();
        std::this_thread::sleep_for(500ms);
        loop.stop();
        REQUIRE(loop.stats().counter_resets_detected == 1);
        REQUIRE(loop.stats().write_errors == 0);
    }

    const std::string where = "FROM metrics WHERE host_name='" + dbtest::kTestHost +
                              "' AND key='vllm.step.decode' AND attributes->>'iteration'=";
    REQUIRE(probe.scalar("SELECT count(*) " + where + "'7'") == "1");  // the old engine's last tick
    REQUIRE(probe.scalar("SELECT count(*) " + where + "'8'") == "0");  // the restart tick
    REQUIRE(probe.scalar("SELECT count(*) " + where + "'9'") == "1");  // the tick after it
    // The next tick's record is in a later window than the old engine's.
    const auto start_of = [&](const char* iteration) {
        return "(SELECT w.window_start FROM metrics m JOIN windows w USING (window_id) WHERE m.host_name='" +
               std::string(dbtest::kTestHost) + "' AND m.key='vllm.step.decode' AND m.attributes->>'iteration'='" +
               iteration + "')";
    };
    REQUIRE(probe.scalar("SELECT " + start_of("9") + " > " + start_of("7")) == "t");
    probe.clean();
}

TEST_CASE("the closing-batch queue holds ten minutes of windows, whatever their length") {
    using std::chrono::milliseconds;
    REQUIRE(gitm::max_pending_closing(milliseconds(1000)) == 600);
    REQUIRE(gitm::max_pending_closing(milliseconds(120000)) == 5);
    REQUIRE(gitm::max_pending_closing(milliseconds(250)) == 2400);
    REQUIRE(gitm::max_pending_closing(milliseconds(400000)) == 2);  // rounded up: an outage under 10 min is covered
    REQUIRE(gitm::max_pending_closing(milliseconds(3600000)) == 1);  // never none
}
