#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <nlohmann/json.hpp>

#include <thread>

#include "self_cost.h"

using namespace std::chrono_literals;
using Catch::Matchers::WithinAbs;
using gitm::ProcessSample;
using gitm::SelfCost;
using gitm::TickCost;

namespace {

const SelfCost::Clock::time_point t0 = SelfCost::Clock::now();

// A reader whose CPU time, memory and threads the test controls.
struct FakeProcess {
    double cpu = 0;
    std::uint64_t rss = 100'000'000;
    int threads = 4;
    SelfCost::Reader reader() {
        return [this] { return ProcessSample{cpu, rss, threads}; };
    }
};

TickCost tick(double total_ms, double scrape = 0, double gpu = 0, double merge = 0, double emit = 0,
              std::uint64_t backlog = 0, std::uint64_t dropped = 0) {
    TickCost t;
    t.tick_ms = total_ms;
    t.prom_scrape_ms = scrape;
    t.gpu_poll_ms = gpu;
    t.merge_ms = merge;
    t.emit_ms = emit;
    t.backlog_rows = backlog;
    t.dropped = dropped;
    return t;
}

}  // namespace

TEST_CASE("CPU percent is the CPU time used since the last tick, as a share of one core") {
    FakeProcess proc;
    std::vector<std::string> lines;
    SelfCost sc("host", 42, 0s, [&](const std::string& l) { lines.push_back(l); }, proc.reader(), t0);

    proc.cpu = 0.25;  // 0.25 s of CPU in 1 s = 25 %
    sc.record(tick(1), t0 + 1s);
    proc.cpu = 0.75;  // 0.5 s in the next second = 50 %
    sc.record(tick(1), t0 + 2s);
    proc.cpu = 1.0;
    sc.record(tick(1), t0 + 3s);  // 25 % again

    const auto j = nlohmann::json::parse(sc.summary(t0 + 3s));
    REQUIRE_THAT(j["gitm.collector.process.cpu_percent"]["mean"].get<double>(), WithinAbs(33.333, 0.001));
    REQUIRE_THAT(j["gitm.collector.process.cpu_percent"]["max"].get<double>(), WithinAbs(50.0, 0.001));
    REQUIRE(lines.empty());  // interval 0: no periodic lines
}

TEST_CASE("a CPU clock that goes backwards never gives a negative percentage") {
    FakeProcess proc;
    proc.cpu = 5.0;
    SelfCost sc("host", 1, 0s, [](const std::string&) {}, proc.reader(), t0);
    proc.cpu = 4.0;
    sc.record(tick(1), t0 + 1s);
    const auto j = nlohmann::json::parse(sc.summary(t0 + 1s));
    REQUIRE(j["gitm.collector.process.cpu_percent"]["max"].get<double>() == 0.0);
}

TEST_CASE("a periodic line covers one interval, carries the design note's keys, then resets") {
    FakeProcess proc;
    std::vector<std::string> lines;
    SelfCost sc("host", 42, 3s, [&](const std::string& l) { lines.push_back(l); }, proc.reader(), t0);

    proc.cpu = 0.3;
    sc.record(tick(2.0, 1.0, 0.5, 0.25, 0.25, 10, 0), t0 + 1s);
    sc.record(tick(4.0, 3.0, 0.5, 0.25, 0.25, 30, 2), t0 + 2s);
    REQUIRE(lines.empty());  // 2 s into a 3 s interval
    sc.record(tick(6.0, 5.0, 0.5, 0.25, 0.25, 20, 1), t0 + 3s);

    REQUIRE(lines.size() == 1);
    const auto j = nlohmann::json::parse(lines[0]);
    REQUIRE(j["host.name"] == "host");
    REQUIRE(j["service.instance.id"] == "host:42");
    REQUIRE(j["ticks"] == 3);
    REQUIRE_THAT(j["gitm.collector.tick.duration_ms"]["mean"].get<double>(), WithinAbs(4.0, 0.001));
    REQUIRE_THAT(j["gitm.collector.tick.duration_ms"]["max"].get<double>(), WithinAbs(6.0, 0.001));
    REQUIRE_THAT(j["gitm.collector.stage.duration_ms"]["prom_scrape"].get<double>(), WithinAbs(3.0, 0.001));
    REQUIRE_THAT(j["gitm.collector.stage.duration_ms"]["gpu_poll"].get<double>(), WithinAbs(0.5, 0.001));
    REQUIRE(j["gitm.collector.process.rss_bytes"]["last"] == 100'000'000);
    REQUIRE(j["gitm.collector.process.thread_count"]["last"] == 4);
    REQUIRE(j["gitm.collector.backlog_depth"]["max"] == 30);
    REQUIRE(j["gitm.collector.dropped_count"] == 3);  // summed over the interval

    sc.record(tick(1), t0 + 4s);
    REQUIRE(lines.size() == 1);  // the next interval has not elapsed
    sc.record(tick(1), t0 + 5s);
    sc.record(tick(1), t0 + 6s);
    REQUIRE(lines.size() == 2);
    REQUIRE(nlohmann::json::parse(lines[1])["ticks"] == 3);  // counts restarted
}

TEST_CASE("the summary covers the whole run: p95 tick time, peak memory, peak threads") {
    FakeProcess proc;
    SelfCost sc("host", 1, 0s, [](const std::string&) {}, proc.reader(), t0);
    for (int i = 1; i <= 20; ++i) {
        proc.rss = 100'000'000 + static_cast<std::uint64_t>(i) * 1000;
        proc.threads = i == 7 ? 9 : 4;
        sc.record(tick(i), t0 + std::chrono::seconds(i));
    }
    const auto j = nlohmann::json::parse(sc.summary(t0 + 20s));
    REQUIRE(j["ticks"] == 20);
    REQUIRE_THAT(j["seconds"].get<double>(), WithinAbs(20.0, 0.001));
    // Read back from 5%-wide buckets: never below the exact 19 ms, at most one bucket above it.
    const double p95 = j["gitm.collector.tick.duration_ms"]["p95"].get<double>();
    REQUIRE(p95 >= 19.0);
    REQUIRE(p95 <= 19.0 * 1.05 + 0.001);
    REQUIRE_THAT(j["gitm.collector.tick.duration_ms"]["max"].get<double>(), WithinAbs(20.0, 0.001));
    REQUIRE(j["gitm.collector.process.rss_bytes"]["max"] == 100'020'000);
    REQUIRE(j["gitm.collector.process.rss_bytes"]["last"] == 100'020'000);
    REQUIRE(j["gitm.collector.process.thread_count"]["max"] == 9);
    REQUIRE(j["gitm.collector.process.thread_count"]["last"] == 4);
}

TEST_CASE("the p95 stays within a bucket of the truth over a long run, with fixed memory") {
    FakeProcess proc;
    SelfCost sc("host", 1, 0s, [](const std::string&) {}, proc.reader(), t0);
    // 100,000 ticks: 96% at 5 ms and 4% at 500 ms, so the true p95 is 5 ms.
    for (int i = 0; i < 100'000; ++i) sc.record(tick(i % 25 == 0 ? 500 : 5), t0 + std::chrono::milliseconds(i));
    const auto j = nlohmann::json::parse(sc.summary(t0 + 100s));
    const double p95 = j["gitm.collector.tick.duration_ms"]["p95"].get<double>();
    REQUIRE(p95 >= 5.0);
    REQUIRE(p95 <= 5.0 * 1.05 + 0.001);
    REQUIRE_THAT(j["gitm.collector.tick.duration_ms"]["max"].get<double>(), WithinAbs(500.0, 0.001));
}

TEST_CASE("an empty run still summarizes without dividing by zero") {
    FakeProcess proc;
    SelfCost sc("host", 1, 0s, [](const std::string&) {}, proc.reader(), t0);
    const auto j = nlohmann::json::parse(sc.summary(t0 + 5s));
    REQUIRE(j["ticks"] == 0);
    REQUIRE(j["gitm.collector.tick.duration_ms"]["mean"].get<double>() == 0.0);
}

TEST_CASE("the real reader sees this process: some memory, at least one thread, CPU that only grows") {
    const auto a = gitm::read_process_sample();
    REQUIRE(a.rss_bytes > 1'000'000);  // a test binary with Catch2 is well over 1 MB resident
    REQUIRE(a.threads >= 1);

    volatile double sink = 0;
    for (int i = 0; i < 20'000'000; ++i) sink = sink + i * 0.5;  // burn a little CPU
    const auto b = gitm::read_process_sample();
    REQUIRE(b.cpu_seconds >= a.cpu_seconds);
    REQUIRE(b.cpu_seconds > 0);
}

TEST_CASE("the real reader counts a thread that is alive") {
    const auto before = gitm::read_process_sample().threads;
    std::atomic<bool> done{false};
    std::thread t([&] {
        while (!done) std::this_thread::sleep_for(5ms);
    });
    std::this_thread::sleep_for(50ms);
    const auto during = gitm::read_process_sample().threads;
    done = true;
    t.join();
    REQUIRE(during >= before + 1);
}
