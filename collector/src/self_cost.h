#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>

#include "window.h"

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
    double log_read_ms = 0;     // reading and parsing new engine-log lines
    double merge_ms = 0;        // parsing and turning samples into rows
    double emit_ms = 0;         // handing batches to the writer queue
    std::uint64_t backlog_rows = 0;  // rows queued for the writer at the end of the tick
};

// The collector's own overhead: CPU, memory, threads, tick and stage timings and backlog, totalled
// in memory over a window's ticks and handed over when the window closes, for its windows row.
// Not thread-safe; the scrape thread owns it.
class SelfCost {
public:
    using Clock = std::chrono::steady_clock;
    using Reader = std::function<ProcessSample()>;

    explicit SelfCost(Reader reader = read_process_sample, Clock::time_point start = Clock::now());

    // Call once per tick. CPU % is the CPU time used since the previous call, as a share of one core.
    void record(const TickCost& tick, Clock::time_point now);

    // The ticks recorded since the last call, then starts over; nullopt if there were none.
    std::optional<WindowSelfCost> take_window();

private:
    struct Acc {
        std::uint64_t n = 0;
        double tick_sum = 0, tick_max = 0;
        double scrape_sum = 0, gpu_sum = 0, log_sum = 0, merge_sum = 0, emit_sum = 0;
        double cpu_sum = 0, cpu_max = 0;
        std::uint64_t rss_last = 0, rss_max = 0;
        int threads_last = 0, threads_max = 0;
        std::uint64_t backlog_max = 0;
    };

    Reader reader_;
    Clock::time_point last_record_;
    double last_cpu_seconds_;
    Acc acc_;
};

}  // namespace gitm
