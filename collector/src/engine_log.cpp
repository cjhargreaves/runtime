#include "engine_log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace gitm {

namespace {

bool has(const std::vector<std::string>& fields, const std::string& name) {
    return std::find(fields.begin(), fields.end(), name) != fields.end();
}

// The whole string as a number, or false.
bool to_number(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size();
}

}  // namespace

EngineLogTable EngineLogTable::load(const std::filesystem::path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("engine log: cannot open " + file.string());
    const auto doc = nlohmann::json::parse(in);

    EngineLogTable table;
    table.engine_ = doc.at("engine").get<std::string>();
    for (const auto& l : doc.at("lines")) {
        LogLineSpec spec;
        spec.name = l.at("name").get<std::string>();
        spec.contains = l.at("contains").get<std::string>();
        const auto pattern = l.at("regex").get<std::string>();
        try {
            spec.regex = std::regex(pattern);
        } catch (const std::regex_error& e) {
            throw std::runtime_error("engine log: line '" + spec.name + "' has a bad regex: " + e.what());
        }
        spec.fields = l.at("fields").get<std::vector<std::string>>();
        if (spec.regex.mark_count() != spec.fields.size())
            throw std::runtime_error("engine log: line '" + spec.name + "' has " +
                                     std::to_string(spec.regex.mark_count()) + " regex groups but " +
                                     std::to_string(spec.fields.size()) + " fields");
        if (l.contains("derive"))
            for (const auto& d : l.at("derive")) {
                LogDerivedField f{d.at("name").get<std::string>(), d.at("from").get<std::string>(),
                                  d.value("minus", std::string()), d.value("scale", 1.0)};
                if (!has(spec.fields, f.from) || (!f.minus.empty() && !has(spec.fields, f.minus)))
                    throw std::runtime_error("engine log: derived field '" + f.name + "' uses an unknown field");
                spec.derived.push_back(std::move(f));
            }
        auto known = spec.fields;
        for (const auto& d : spec.derived) known.push_back(d.name);
        if (has(spec.fields, "context_tokens") && has(spec.fields, "generation_tokens")) known.push_back("mixed");
        for (const auto& r : l.at("rows")) {
            LogRowSpec row;
            row.key = r.at("key").get<std::string>();
            if (!r.at("value").is_null()) row.value = r.at("value").get<std::string>();
            if (r.contains("when")) row.when = r.at("when").get<std::string>();
            if (!row.when.empty() && !has(known, row.when))
                throw std::runtime_error("engine log: row '" + row.key + "' has unknown condition field '" + row.when + "'");
            if (r.contains("attributes")) row.attributes = r.at("attributes").get<std::vector<std::string>>();
            for (const auto& name : row.attributes)
                if (!has(known, name))
                    throw std::runtime_error("engine log: row '" + row.key + "' names unknown field '" + name + "'");
            if (!row.value.empty() && !has(known, row.value))
                throw std::runtime_error("engine log: row '" + row.key + "' takes its value from unknown field '" +
                                         row.value + "'");
            spec.rows.push_back(std::move(row));
        }
        if (spec.rows.empty()) throw std::runtime_error("engine log: line '" + spec.name + "' makes no rows");
        if (l.contains("count_unmatched")) spec.count_unmatched = l.at("count_unmatched").get<bool>();
        if (l.contains("sequence")) {
            spec.sequence = l.at("sequence").get<std::string>();
            if (!has(spec.fields, spec.sequence))
                throw std::runtime_error("engine log: line '" + spec.name + "' has unknown sequence field '" +
                                         spec.sequence + "'");
        }
        table.lines_.push_back(std::move(spec));
    }
    return table;
}

void EngineLogParser::parse(const std::string& line, std::vector<LogRecord>& out) {
    for (const auto& spec : table_.lines()) {
        if (line.find(spec.contains) == std::string::npos) continue;
        std::smatch m;
        if (!std::regex_search(line, m, spec.regex)) {
            if (spec.count_unmatched) ++unparsed_;
            continue;
        }
        std::map<std::string, std::string> fields;
        for (std::size_t i = 0; i < spec.fields.size(); ++i) fields[spec.fields[i]] = m[i + 1].str();
        for (const auto& d : spec.derived) {
            double a = 0, b = 0;
            if (!to_number(fields[d.from], a)) continue;  // left empty: not a number
            if (!d.minus.empty() && !to_number(fields[d.minus], b)) continue;
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.9g", d.minus.empty() ? a * d.scale : a - b);
            fields[d.name] = buf;
        }

        if (!spec.sequence.empty()) {
            double n = 0;
            if (to_number(fields[spec.sequence], n)) {
                const auto engine = fields.count("engine") ? fields["engine"] : "";
                const auto [it, first] = last_sequence_.try_emplace(spec.name + '\x1f' + engine, 0);
                const auto value = static_cast<long long>(n);
                // Lower or equal means the engine restarted and its count started over: not a gap.
                if (!first && value > it->second + 1) missed_ += static_cast<std::uint64_t>(value - it->second - 1);
                it->second = value;
            }
        }

        if (fields.count("context_tokens") && fields.count("generation_tokens")) {
            double ctx = 0, gen = 0;
            to_number(fields["context_tokens"], ctx);
            to_number(fields["generation_tokens"], gen);
            fields["mixed"] = ctx > 0 && gen > 0 ? "true" : "false";
        }

        for (const auto& row : spec.rows) {
            if (!row.when.empty()) {
                double w = 0;
                if (!to_number(fields[row.when], w) || w <= 0) continue;
            }
            LogRecord r;
            r.key = row.key;
            if (row.value.empty()) {
                r.value = std::numeric_limits<double>::quiet_NaN();
            } else if (!to_number(fields[row.value], r.value)) {
                ++unparsed_;
                continue;
            }
            for (const auto& name : row.attributes) r.attributes[name] = fields[name];
            out.push_back(std::move(r));
        }
        return;  // one line is one kind
    }
}

}  // namespace gitm
