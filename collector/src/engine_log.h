#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace gitm {

// One row a parsed engine-log line becomes; the aggregator adds the host, the window and the time.
struct LogRecord {
    std::string key;
    double value = 0;
    std::map<std::string, std::string> attributes;
};

// A row made from a matched line: `value` and `attributes` name the line's fields. An empty `value` stores NaN
// (the line has no number for it, e.g. SGLang's step time). With `when`, the row is made only when that field
// is a number above 0 (e.g. a prefill row only for a step with prefill tokens).
struct LogRowSpec {
    std::string key;
    std::string value;
    std::vector<std::string> attributes;
    std::string when;
};

// A field computed from another: `from` minus `minus` (e.g. a time between two timestamps), or `from` times
// `scale` (e.g. a percent as a fraction).
struct LogDerivedField {
    std::string name;
    std::string from;
    std::string minus;  // empty: scaled instead
    double scale = 1;
};

// One kind of log line. `contains` is a plain substring checked before the regex, so most lines cost
// one search. Each regex group fills the field of the same position.
struct LogLineSpec {
    std::string name;
    std::string contains;
    std::regex regex;
    std::vector<std::string> fields;
    std::vector<LogDerivedField> derived;  // computed after the match; rows may name them like fields
    std::vector<LogRowSpec> rows;
    bool count_unmatched = false;  // a line with `contains` that the regex misses is counted as unparsed
    std::string sequence;          // a field that rises by one from line to line; a jump is counted as missed lines
};

// The log lines the collector reads from an engine's log, loaded from a data file (data/<engine>_engine_log.json)
// so a changed log format is a file edit and a restart, not a rebuild.
class EngineLogTable {
public:
    // Throws std::runtime_error on an unreadable file, a bad regex, a group count that does not match
    // `fields`, a row naming a field the line does not have, or a derived field from unknown fields.
    static EngineLogTable load(const std::filesystem::path& file);

    const std::string& engine() const { return engine_; }
    const std::vector<LogLineSpec>& lines() const { return lines_; }

private:
    std::string engine_;
    std::vector<LogLineSpec> lines_;
};

// Turns log lines into records. A line with both `context_tokens` and `generation_tokens` fields also gets a
// `mixed` field ("true" when both are above 0) that its rows may name. Not thread-safe.
class EngineLogParser {
public:
    explicit EngineLogParser(const EngineLogTable& table) : table_(table) {}

    void parse(const std::string& line, std::vector<LogRecord>& out);

    std::uint64_t unparsed() const { return unparsed_; }
    std::uint64_t missed() const { return missed_; }

private:
    const EngineLogTable& table_;
    std::uint64_t unparsed_ = 0;
    std::uint64_t missed_ = 0;
    std::map<std::string, long long> last_sequence_;  // per line name and engine index
};

}  // namespace gitm
