#pragma once

#include <string_view>

namespace gitm {

inline bool starts_with(std::string_view s, std::string_view prefix) { return s.substr(0, prefix.size()) == prefix; }

inline bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

// Whether a metric name belongs to an engine's family: "<engine>:..." or "<engine>_...".
inline bool in_engine_family(std::string_view name, std::string_view engine) {
    return starts_with(name, engine) && name.size() > engine.size() && (name[engine.size()] == ':' || name[engine.size()] == '_');
}

}  // namespace gitm
