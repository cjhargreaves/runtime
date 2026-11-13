#include "prometheus_parser.h"

#include <cstdlib>
#include <optional>

namespace gitm {

namespace {

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r'; }

bool is_name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == ':';
}

void skip_spaces(std::string_view s, std::size_t& i) {
    while (i < s.size() && is_space(s[i])) ++i;
}

// Reads a double-quoted label value starting at the opening quote. Quote-aware, so a
// value containing '}' or spaces is read whole. Leaves i just past the closing quote.
std::optional<std::string> read_quoted(std::string_view s, std::size_t& i) {
    if (i >= s.size() || s[i] != '"') return std::nullopt;
    ++i;
    std::string out;
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') return out;
        if (c != '\\') {
            out += c;
            continue;
        }
        if (i >= s.size()) return std::nullopt;
        const char e = s[i++];
        if (e == 'n') out += '\n';
        else if (e == '\\' || e == '"') out += e;
        else {
            out += '\\';
            out += e;
        }
    }
    return std::nullopt;  // unterminated
}

std::optional<Sample> parse_line(std::string_view line) {
    Sample sample;
    std::size_t i = 0;
    while (i < line.size() && is_name_char(line[i])) ++i;
    if (i == 0) return std::nullopt;
    sample.name = std::string(line.substr(0, i));

    skip_spaces(line, i);
    if (i < line.size() && line[i] == '{') {
        ++i;
        while (true) {
            skip_spaces(line, i);
            if (i >= line.size()) return std::nullopt;
            if (line[i] == '}') {
                ++i;
                break;
            }
            const std::size_t start = i;
            while (i < line.size() && is_name_char(line[i])) ++i;
            if (i == start) return std::nullopt;
            const std::string key(line.substr(start, i - start));
            skip_spaces(line, i);
            if (i >= line.size() || line[i] != '=') return std::nullopt;
            ++i;
            skip_spaces(line, i);
            auto value = read_quoted(line, i);
            if (!value) return std::nullopt;
            sample.labels[key] = std::move(*value);
            skip_spaces(line, i);
            if (i < line.size() && line[i] == ',') ++i;  // trailing comma is allowed
        }
    }

    skip_spaces(line, i);
    const std::size_t vstart = i;
    while (i < line.size() && !is_space(line[i])) ++i;
    if (i == vstart) return std::nullopt;
    const std::string token(line.substr(vstart, i - vstart));
    char* end = nullptr;
    sample.value = std::strtod(token.c_str(), &end);  // also accepts NaN, +Inf, -Inf
    if (end != token.c_str() + token.size()) return std::nullopt;
    // Anything after the value is an optional timestamp; it is not used.
    return sample;
}

}  // namespace

ParseResult parse_exposition(std::string_view text) {
    ParseResult result;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t eol = text.find('\n', pos);
        std::string_view line = text.substr(pos, eol == std::string_view::npos ? std::string_view::npos : eol - pos);
        pos = eol == std::string_view::npos ? text.size() : eol + 1;

        std::size_t b = 0;
        skip_spaces(line, b);
        line.remove_prefix(b);
        while (!line.empty() && is_space(line.back())) line.remove_suffix(1);
        if (line.empty() || line.front() == '#') continue;

        if (auto sample = parse_line(line)) result.samples.push_back(std::move(*sample));
        else ++result.skipped;
    }
    return result;
}

}  // namespace gitm
