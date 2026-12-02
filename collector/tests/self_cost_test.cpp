#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <atomic>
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
              std::uint64_t backlog = 0, double log = 0) {
    TickCost t;
    t.log_read_ms = log;
    t.tick_ms = total_ms;
    t.prom_scrape_ms = scrape;
    t.gpu_poll_ms = gpu;
    t.merge_ms = merge;
    t.emit_ms = emit;
    t.backlog_rows = backlog;
    return t;
}

}  // namespace

TEST_CASE("CPU percent is the CPU time used since the last tick, as a share of one core") {
    FakeProcess proc;
    SelfCost sc(proc.reader(), t0);

    proc.cpu = 0.25;  // 0.25 s of CPU in 1 s = 25 %
    sc.record(tick(1), t0 + 1s);
    proc.cpu = 0.75;  // 0.5 s in the next second = 50 %
    sc.record(tick(1), t0 + 2s);
    proc.cpu = 1.0;
    sc.record(tick(1), t0 + 3s);  // 25 % again

    const auto w = sc.take_window();
    REQUIRE(w.has_value());
    REQUIRE_THAT(w->cpu_percent_mean, WithinAbs(33.333, 0.001));
    REQUIRE_THAT(w->cpu_percent_max, WithinAbs(50.0, 0.001));
}

TEST_CASE("a CPU clock that goes backwards never gives a negative percentage") {
    FakeProcess proc;
    proc.cpu = 5.0;
    SelfCost sc(proc.reader(), t0);
    proc.cpu = 4.0;
    sc.record(tick(1), t0 + 1s);
    REQUIRE(sc.take_window()->cpu_percent_max == 0.0);
}

TEST_CASE("a window's total holds means and peaks over its ticks, then starts over") {
    FakeProcess proc;
    SelfCost sc(proc.reader(), t0);

    sc.record(tick(2.0, 1.0, 0.5, 0.25, 0.25, 10, 0.1), t0 + 1s);
    proc.rss = 300'000'000;
    proc.threads = 6;
    sc.record(tick(4.0, 3.0, 0.5, 0.25, 0.25, 30, 0.2), t0 + 2s);
    proc.rss = 200'000'000;
    proc.threads = 5;
    sc.record(tick(3.0, 2.0, 0.5, 0.25, 0.25, 20, 0.6), t0 + 3s);

    const auto w = sc.take_window();
    REQUIRE(w.has_value());
    REQUIRE_THAT(w->tick_ms_mean, WithinAbs(3.0, 1e-9));
    REQUIRE_THAT(w->tick_ms_max, WithinAbs(4.0, 1e-9));
    REQUIRE_THAT(w->prom_scrape_ms_mean, WithinAbs(2.0, 1e-9));
    REQUIRE_THAT(w->gpu_poll_ms_mean, WithinAbs(0.5, 1e-9));
    REQUIRE_THAT(w->log_read_ms_mean, WithinAbs(0.3, 1e-9));
    REQUIRE_THAT(w->merge_ms_mean, WithinAbs(0.25, 1e-9));
    REQUIRE_THAT(w->emit_ms_mean, WithinAbs(0.25, 1e-9));
    REQUIRE(w->rss_bytes_last == 200'000'000);
    REQUIRE(w->rss_bytes_max == 300'000'000);
    REQUIRE(w->threads_last == 5);
    REQUIRE(w->threads_max == 6);
    REQUIRE(w->backlog_rows_max == 30);

    // The next window holds only its own ticks.
    sc.record(tick(1.0), t0 + 4s);
    const auto next = sc.take_window();
    REQUIRE(next.has_value());
    REQUIRE_THAT(next->tick_ms_max, WithinAbs(1.0, 1e-9));
    REQUIRE(next->log_read_ms_mean == 0.0);
    REQUIRE(next->backlog_rows_max == 0);
}

TEST_CASE("a window with no recorded ticks has no self-cost, not zeros") {
    FakeProcess proc;
    SelfCost sc(proc.reader(), t0);
    REQUIRE_FALSE(sc.take_window().has_value());
    sc.record(tick(1), t0 + 1s);
    REQUIRE(sc.take_window().has_value());
    REQUIRE_FALSE(sc.take_window().has_value());  // taken: nothing left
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
