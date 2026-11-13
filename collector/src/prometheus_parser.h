#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace gitm {

// One line of Prometheus text exposition: name{labels} value. Labels are kept
// as scraped (including `le` on histogram buckets and `engine` on per-engine
// series), so nothing is summed or dropped here.
struct Sample {
    std::string name;
    std::map<std::string, std::string> labels;
    double value;
};

struct ParseResult {
    std::vector<Sample> samples;
    std::size_t skipped = 0;  // lines that were neither blank, a comment, nor a valid sample
};

// Fail-open: a malformed line is counted in `skipped` and the rest still parses.
// # HELP / # TYPE lines are ignored; a sample's shape comes from the alias table.
ParseResult parse_exposition(std::string_view text);

}  // namespace gitm
