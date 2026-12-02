#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace gitm {

using TimePoint = std::chrono::system_clock::time_point;

// How complete a window's gauge series is, stored on the window's own record. The
// difference between ticks_expected and ticks_taken is the gap; the rest say why.
struct WindowCoverage {
    std::uint64_t ticks_expected = 0;  // window duration / tick interval
    std::uint64_t ticks_taken = 0;     // successful scrapes whose gauge rows landed in the window
    std::uint64_t ticks_skipped = 0;   // ticks skipped because an earlier tick ran past their deadline
    std::uint64_t scrape_failures = 0;
    std::uint64_t batches_dropped = 0; // writer queue was full
};

// The collector's own cost over a window's ticks, stored on the window's own record when it closes.
// No p95 (it cannot be combined across windows) and no drop count (batches_dropped has it).
struct WindowSelfCost {
    double cpu_percent_mean = 0, cpu_percent_max = 0;  // process CPU, % of one core
    std::uint64_t rss_bytes_last = 0, rss_bytes_max = 0;
    int threads_last = 0, threads_max = 0;
    double tick_ms_mean = 0, tick_ms_max = 0;
    double prom_scrape_ms_mean = 0, gpu_poll_ms_mean = 0, log_read_ms_mean = 0, merge_ms_mean = 0, emit_ms_mean = 0;
    std::uint64_t backlog_rows_max = 0;
};

// Where a window's telemetry came from, stored on the window's own record so that no join is
// needed to tell. An empty field is stored as NULL.
struct WindowSource {
    std::string model_name;      // the served model: the model_name label vLLM puts on its metrics
    std::string engine_name;     // from the alias table ("vllm"), so another engine is just another table
    std::string engine_version;  // from the engine's /version endpoint, when it answers
};

}  // namespace gitm
