#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gitm {

// GaugeOnChange: a gauge that is constant for long stretches (a start time, a memory size); stored only
// when a series is first seen or its value changes.
enum class Shape { Gauge, Counter, Histogram, HistogramSumCount, Info, GaugeOnChange };

// A shape's name in the data files ("gauge", "histogram_sum_count", ...); throws on an unknown one.
Shape parse_shape(const std::string& s);

// Shapes that are stored as a per-window delta rather than as read.
inline bool has_deltas(Shape s) { return s == Shape::Counter || s == Shape::Histogram || s == Shape::HistogramSumCount; }

// Which part of a family a scraped sample name is. Histograms expose
// <family>_bucket / _sum / _count; everything else is a plain Value.
enum class Component { Value, Bucket, Sum, Count };

struct AliasEntry {
    std::string core_key;
    Shape shape;
    std::string cadence;
    std::vector<std::string> spellings;  // bare family names, without vllm:/vllm_
    bool unprefixed = false;             // spellings are full names (e.g. process_start_time_seconds), no prefix
};

struct Match {
    std::size_t entry_index;
    Component component;
    std::map<std::string, std::string> attributes;  // e.g. token_type for token usage
};

// Maps a scraped vLLM sample name to its core key. Loaded from a data file so a
// vLLM rename is a one-line edit there, not a C++ change.
class AliasTable {
public:
    // Throws std::runtime_error on an unreadable file, a bad shape, or a sample
    // name that two entries both claim.
    static AliasTable load(const std::filesystem::path& file);

    // No entries and no engine, for a run with no engine (--mode gpu-only): windows carry GPU rows only.
    static AliasTable none() { return AliasTable{}; }

    // nullopt means "no known family": the caller keeps it as vllm.unmapped.<raw>.
    std::optional<Match> resolve(std::string_view sample_name) const;

    const std::vector<AliasEntry>& entries() const { return entries_; }
    // Which engine this table describes ("vllm"); empty if the file does not say.
    const std::string& engine() const { return engine_; }

private:
    // Transparent hashing lets resolve() look up a string_view without building a std::string.
    struct NameHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };

    std::string engine_;
    std::vector<AliasEntry> entries_;
    std::unordered_map<std::string, Match, NameHash, std::equal_to<>> by_sample_name_;
};

}  // namespace gitm
