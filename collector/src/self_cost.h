#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace gitm {

// What the OS says about this process right now.
struct ProcessSample {
    double cpu_seconds = 0;  // user + system CPU time since the process started
    std::uint64_t rss_bytes = 0;  // resident memory now, not the peak
    int threads = 0;
};

// Reads the sample for this process. Linux uses /proc/self; macOS uses Mach. Anything it
// cannot read comes back as zero.
ProcessSample read_process_sample();

// What one tick of the scrape loop cost, in the stages the design note names.
struct TickCost {
    double tick_ms = 0;         // the whole tick
    double prom_scrape_ms = 0;  // fetching /metrics
    double gpu_poll_ms = 0;     // reading the GPU source
    double merge_ms = 0;        // parsing and turning samples into rows
    double emit_ms = 0;         // handing batches to the writer queue
    std::uint64_t backlog_rows = 0;  // rows queued for the writer at the end of the tick
    std::uint64_t dropped = 0;       // batches dropped this tick because the queue was full
};

// The collector's own overhead: CPU, memory, threads, tick and stage timings, backlog and
// drops, under the gitm.collector.* keys from the design note. Log-only: nothing here
// touches the database. Not thread-safe; the scrape thread owns it.
class SelfCost {
public:
    using Clock = std::chrono::steady_clock;
    using Reader = std::function<ProcessSample()>;
    using Sink = std::function<void(const std::string&)>;

    // `log_interval` of 0 means no periodic lines (the whole-run summary still works).
    SelfCost(std::string host_name, long pid, std::chrono::seconds log_interval, Sink sink,
             Reader reader = read_process_sample, Clock::time_point start = Clock::now());

    // Call once per tick. Computes CPU % from the change since the last call and, when the
    // log interval has elapsed, writes one JSON line covering that interval to the sink.
    void record(const TickCost& tick, Clock::time_point now);

    // One JSON object covering the whole run so far, including p95 tick time and peaks.
    std::string summary(Clock::time_point now) const;

private:
    struct Acc {
        std::uint64_t n = 0;
        double tick_sum = 0, tick_max = 0;
        double scrape_sum = 0, gpu_sum = 0, merge_sum = 0, emit_sum = 0;
        double cpu_sum = 0, cpu_max = 0;
        std::uint64_t rss_last = 0, rss_max = 0;
        int threads_last = 0, threads_max = 0;
        std::uint64_t backlog_max = 0, dropped_sum = 0;
    };
    static void add(Acc& a, const TickCost& t, double cpu_percent, const ProcessSample& s);
    std::string json(const Acc& a, double seconds, bool with_p95) const;

    std::string host_name_;
    long pid_;
    std::chrono::seconds interval_;
    Sink sink_;
    Reader reader_;

    Clock::time_point start_;
    Clock::time_point last_record_;
    Clock::time_point interval_start_;
    double last_cpu_seconds_;
    Acc interval_acc_;
    Acc run_acc_;
    // Tick times of the whole run in log-spaced buckets (5% wide, from 0.01 ms up), for the p95: a
    // fixed 3 KB however long the collector runs, where one number per tick would grow without bound.
    static constexpr std::size_t kTickBuckets = 400;
    static constexpr double kTickMinMs = 0.01;
    static constexpr double kTickStep = 1.05;
    static std::size_t tick_bucket(double ms);
    std::array<std::uint64_t, kTickBuckets> tick_hist_{};
    double tick_percentile(double fraction) const;
};

}  // namespace gitm
