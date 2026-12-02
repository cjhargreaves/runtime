#include "alias_table.h"

#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace gitm {

Shape parse_shape(const std::string& s) {
    if (s == "gauge") return Shape::Gauge;
    if (s == "counter") return Shape::Counter;
    if (s == "histogram") return Shape::Histogram;
    if (s == "histogram_sum_count") return Shape::HistogramSumCount;
    if (s == "info") return Shape::Info;
    if (s == "gauge_on_change") return Shape::GaugeOnChange;
    throw std::runtime_error("alias table: unknown shape '" + s + "'");
}

AliasTable AliasTable::load(const std::filesystem::path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("alias table: cannot open " + file.string());
    const auto doc = nlohmann::json::parse(in);

    AliasTable table;
    table.engine_ = doc.value("engine", std::string{});
    const auto prefixes = doc.at("prefixes").get<std::vector<std::string>>();

    for (const auto& e : doc.at("entries")) {
        AliasEntry entry;
        entry.core_key = e.at("core_key").get<std::string>();
        entry.shape = parse_shape(e.at("shape").get<std::string>());
        entry.cadence = e.at("cadence").get<std::string>();
        entry.unprefixed = e.value("unprefixed", false);
        // An unprefixed entry names a family the engine exposes without its prefix (process_*, http_*).
        const std::vector<std::string> no_prefix{""};
        const auto& entry_prefixes = entry.unprefixed ? no_prefix : prefixes;
        const std::size_t index = table.entries_.size();

        auto add = [&](const std::string& full, Component component,
                       const std::map<std::string, std::string>& attributes) {
            if (!table.by_sample_name_.emplace(full, Match{index, component, attributes}).second)
                throw std::runtime_error("alias table: '" + full + "' claimed by two entries");
        };

        for (const auto& sp : e.at("spellings")) {
            const std::string name = sp.is_string() ? sp.get<std::string>() : sp.at("name").get<std::string>();
            std::map<std::string, std::string> attributes;
            if (sp.is_object() && sp.contains("attributes"))
                attributes = sp.at("attributes").get<std::map<std::string, std::string>>();
            entry.spellings.push_back(name);

            for (const auto& prefix : entry_prefixes) {
                const std::string base = prefix + name;
                if (entry.shape == Shape::Histogram || entry.shape == Shape::HistogramSumCount) {
                    // vLLM exposes buckets for both. A sum/count-only entry still
                    // recognizes them so they are not reported as unmapped; the
                    // writer drops Bucket components for that shape.
                    add(base + "_bucket", Component::Bucket, attributes);
                    add(base + "_sum", Component::Sum, attributes);
                    add(base + "_count", Component::Count, attributes);
                } else {
                    add(base, Component::Value, attributes);
                }
            }
        }
        table.entries_.push_back(std::move(entry));
    }
    return table;
}

std::optional<Match> AliasTable::resolve(std::string_view sample_name) const {
    const auto it = by_sample_name_.find(sample_name);
    if (it == by_sample_name_.end()) return std::nullopt;
    return it->second;
}

}  // namespace gitm
