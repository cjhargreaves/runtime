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

// Where a window's telemetry came from, stored on the window's own record so that no join is
// needed to tell. An empty field is stored as NULL.
struct WindowSource {
    std::string model_name;      // the served model: the model_name label vLLM puts on its metrics
    std::string engine_name;     // from the alias table ("vllm"), so another engine is just another table
    std::string engine_version;  // from the engine's /version endpoint, when it answers
};

}  // namespace gitm
