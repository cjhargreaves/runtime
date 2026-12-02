#include "signal_names.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace gitm {

namespace {

const std::vector<SignalNames::LabelTo> kNone;
const std::vector<SignalNames::RowSource> kNoRows;

// "200" -> "2xx"; a value already a class ("2xx") is kept.
std::string status_class(const std::string& v) { return v.empty() ? v : v.substr(0, 1) + "xx"; }

std::string scaled_bound(const std::string& le, double scale) {
    char* end = nullptr;
    const double v = std::strtod(le.c_str(), &end);
    if (le.empty() || end != le.c_str() + le.size() || le == "+Inf") return le;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.12g", v * scale);
    return buf;
}

}  // namespace

SignalNames SignalNames::load(const std::filesystem::path& file, const AliasTable& table, const EngineLogTable* log) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("signal names: cannot open " + file.string());
    const auto doc = nlohmann::json::parse(in);
    const auto& engine = table.engine();

    std::unordered_map<std::string, Shape> shapes;
    for (const auto& e : table.entries()) shapes.emplace(e.core_key, e.shape);
    const auto info_entry = [&](const std::string& name, const std::string& info) {
        const auto it = shapes.find(info);
        if (it == shapes.end() || it->second != Shape::Info)
            throw std::runtime_error("signal names: '" + name + "': " + engine + " has no info entry '" + info + "'");
    };

    // Each log row key the engine's log table produces, with its attribute names.
    std::map<std::string, std::set<std::string>> log_rows;
    if (log)
        for (const auto& line : log->lines())
            for (const auto& r : line.rows) log_rows[r.key].insert(r.attributes.begin(), r.attributes.end());
    const auto log_row = [&](const std::string& name, const std::string& row) -> const std::set<std::string>* {
        if (!log) return nullptr;
        const auto it = log_rows.find(row);
        if (it == log_rows.end())
            throw std::runtime_error("signal names: '" + name + "': the " + engine + " log table has no row '" + row + "'");
        return &it->second;
    };

    SignalNames names;
    names.engine_ = engine;
    std::set<std::string> seen;
    for (const auto& s : doc.at("signals")) {
        const auto key = s.at("key").get<std::string>();
        if (!seen.insert(key).second) throw std::runtime_error("signal names: '" + key + "' is listed twice");
        const auto shape_name = s.at("shape").get<std::string>();
        if (shape_name == "log") {
            if (!s.contains(engine)) continue;
            const auto& side = s.at(engine);
            ++names.signals_;
            const auto row = side.at("log").get<std::string>();
            log_row(key, row);
            LogName n{key, {}};
            if (side.contains("labels")) n.labels = side.at("labels").get<std::map<std::string, std::string>>();
            names.log_names_.emplace(row, std::move(n));
            continue;
        }
        const auto shape = parse_shape(shape_name);
        if (!s.contains(engine)) continue;  // this signal has no side for this engine
        const auto& side = s.at(engine);
        ++names.signals_;
        if (side.is_object() && side.contains("info")) {
            const auto info = side.at("info").get<std::string>();
            info_entry(key, info);
            names.info_values_[info].push_back({side.at("label").get<std::string>(), key});
        } else if (side.is_object() && side.contains("arg")) {
            names.arg_values_[side.at("arg").get<std::string>()] = key;
        } else if (side.is_object() && side.contains("rows")) {
            RowSource src{key, "", shape, {}};
            if (side.contains("buckets"))
                for (const auto& b : side.at("buckets")) {
                    const auto le = b.get<std::string>();
                    const double bound = le == "+Inf" ? HUGE_VAL : std::strtod(le.c_str(), nullptr);
                    if (!src.buckets.empty() && bound <= src.buckets.back().first)
                        throw std::runtime_error("signal names: '" + key + "': bucket bounds must rise");
                    src.buckets.emplace_back(bound, le);
                }
            if (shape == Shape::Histogram ? src.buckets.empty() || src.buckets.back().second != "+Inf"
                                          : shape != Shape::Counter && shape != Shape::HistogramSumCount)
                throw std::runtime_error("signal names: '" + key +
                                         "': rows sum into a counter or histogram_sum_count, or a histogram with "
                                         "buckets ending at +Inf");
            if (shape != Shape::Histogram && !src.buckets.empty())
                throw std::runtime_error("signal names: '" + key + "': buckets need shape histogram");
            const auto row = side.at("rows").get<std::string>();
            const auto value = side.at("value").get<std::string>();
            if (const auto* fields = log_row(key, row); fields && value != "value" && value != "count" && !fields->count(value))
                throw std::runtime_error("signal names: '" + key + "': log row '" + row + "' has no field '" + value + "'");
            src.value = value;
            names.rows_[row].push_back(std::move(src));
        } else {
            const auto core = side.is_object() ? side.at("core").get<std::string>() : side.get<std::string>();
            const auto it = shapes.find(core);
            if (it == shapes.end())
                throw std::runtime_error("signal names: '" + key + "': " + engine + " has no core key '" + core + "'");
            const auto bad = [&](const std::string& why) {
                throw std::runtime_error("signal names: '" + key + "': " + why);
            };
            Ops ops;
            ops.key = key;
            if (side.is_object()) {
                ops.scale = side.value("scale", 1.0);
                ops.drop_buckets = side.value("drop_buckets", false);
                if (side.contains("labels")) ops.labels = side.at("labels").get<std::map<std::string, std::string>>();
                if (side.contains("coarsen")) ops.coarsen = side.at("coarsen").get<std::map<std::string, std::string>>();
                if (side.contains("sum_over")) ops.sum_over = side.at("sum_over").get<std::set<std::string>>();
                if (side.contains("values"))
                    ops.values = side.at("values").get<std::map<std::string, std::map<std::string, std::string>>>();
                if (side.contains("keep"))
                    ops.keep = side.at("keep").get<std::map<std::string, std::set<std::string>>>();
            }
            const auto source = it->second;
            if (ops.drop_buckets ? source != Shape::Histogram || shape != Shape::HistogramSumCount : source != shape)
                bad("'" + core + "' has another shape in the alias table");
            for (const auto& [label, how] : ops.coarsen)
                if (how != "status_class") bad("unknown coarsening '" + how + "' for '" + label + "'");
            if (ops.merges() && (shape == Shape::Info || shape == Shape::GaugeOnChange))
                bad("an " + std::string(shape == Shape::Info ? "info" : "on-change") + " key can't be summed or coarsened");
            if (ops.scale != 1 && shape == Shape::Info) bad("an info key can't be scaled");
            names.generic_[core] = key;
            if (side.is_object()) names.ops_.emplace(core, std::move(ops));
        }
    }

    if (doc.contains("attributes") && doc.at("attributes").contains(engine))
        for (const auto& [from, to] : doc.at("attributes").at(engine).items())
            names.attribute_names_[from] = to.is_null() ? std::nullopt : std::optional<std::string>(to.get<std::string>());

    if (doc.contains("allowed_args") && doc.at("allowed_args").contains(engine))
        for (const auto& a : doc.at("allowed_args").at(engine)) {
            const auto name = a.get<std::string>();
            if (name.size() > 2 && name.compare(name.size() - 2, 2, ".*") == 0)
                names.allowed_prefixes_.push_back(name.substr(0, name.size() - 1));
            else
                names.allowed_args_.insert(name);
        }
    const auto must_allow = [&](const std::string& what, const std::string& attribute) {
        if (!names.arg_allowed(attribute))
            throw std::runtime_error("signal names: '" + what + "': server arg '" + attribute + "' is not in allowed_args");
    };
    for (const auto& [attribute, key] : names.arg_values_) must_allow(key, attribute);

    std::set<std::string> arg_seen;
    if (doc.contains("args"))
        for (const auto& a : doc.at("args")) {
            const auto name = a.at("name").get<std::string>();
            if (!arg_seen.insert(name).second) throw std::runtime_error("signal names: arg '" + name + "' is listed twice");
            if (!a.contains(engine)) continue;
            const auto& side = a.at(engine);
            if (side.is_object()) {
                const auto info = side.at("info").get<std::string>();
                info_entry(name, info);
                names.info_args_[info].push_back({side.at("label").get<std::string>(), name});
            } else {
                must_allow(name, side.get<std::string>());
                names.arg_names_[side.get<std::string>()] = name;
            }
        }
    return names;
}

const std::string& SignalNames::stored_key(const std::string& core_key) const {
    const auto it = generic_.find(core_key);
    return it == generic_.end() ? core_key : it->second;
}

const SignalNames::Ops* SignalNames::ops(const std::string& core_key) const {
    const auto it = ops_.find(core_key);
    return it == ops_.end() ? nullptr : &it->second;
}

const std::vector<SignalNames::RowSource>& SignalNames::row_sources(const std::string& log_key) const {
    const auto it = rows_.find(log_key);
    return it == rows_.end() ? kNoRows : it->second;
}

bool SignalNames::Ops::kept(const std::map<std::string, std::string>& labels) const {
    for (const auto& [label, values] : keep) {
        const auto it = labels.find(label);
        if (it == labels.end() || !values.count(it->second)) return false;
    }
    return true;
}

std::map<std::string, std::string> SignalNames::Ops::attributes(const std::map<std::string, std::string>& in) const {
    std::map<std::string, std::string> out;
    for (const auto& [k, v] : in) {
        if (sum_over.count(k)) continue;
        const auto c = coarsen.find(k);
        const auto r = labels.find(k);
        std::string value = c == coarsen.end() ? v : status_class(v);
        if (const auto m = values.find(k); m != values.end())
            if (const auto to = m->second.find(v); to != m->second.end()) value = to->second;
        out[r == labels.end() ? k : r->second] = std::move(value);
    }
    if (scale != 1)
        if (const auto le = out.find("le"); le != out.end()) le->second = scaled_bound(le->second, scale);
    return out;
}

const SignalNames::LogName* SignalNames::log_name(const std::string& log_key) const {
    const auto it = log_names_.find(log_key);
    return it == log_names_.end() ? nullptr : &it->second;
}

std::vector<std::string> SignalNames::unnamed(const AliasTable& table, const EngineLogTable* log) const {
    const auto prefix = table.engine() + ".";
    std::vector<std::string> out;
    for (const auto& e : table.entries())
        if (e.core_key.rfind(prefix, 0) == 0 && !generic_.count(e.core_key)) out.push_back(e.core_key);
    if (log) {
        std::set<std::string> rows;
        for (const auto& line : log->lines())
            for (const auto& r : line.rows) rows.insert(r.key);
        for (const auto& r : rows)
            if (r.rfind(prefix, 0) == 0 && !log_names_.count(r)) out.push_back(r);
    }
    return out;
}

const std::vector<SignalNames::LabelTo>& SignalNames::info_values(const std::string& info_key) const {
    const auto it = info_values_.find(info_key);
    return it == info_values_.end() ? kNone : it->second;
}

const std::vector<SignalNames::LabelTo>& SignalNames::info_args(const std::string& info_key) const {
    const auto it = info_args_.find(info_key);
    return it == info_args_.end() ? kNone : it->second;
}

std::optional<std::string> SignalNames::arg_value(const std::string& attribute) const {
    const auto it = arg_values_.find(attribute);
    if (it == arg_values_.end()) return std::nullopt;
    return it->second;
}

bool SignalNames::arg_allowed(const std::string& attribute) const {
    if (allowed_args_.count(attribute)) return true;
    for (const auto& p : allowed_prefixes_)
        if (attribute.rfind(p, 0) == 0) return true;
    return false;
}

void SignalNames::shared_attributes(std::map<std::string, std::string>& a) const {
    if (attribute_names_.empty()) return;
    std::map<std::string, std::string> out;
    for (auto& [k, v] : a) {
        const auto it = attribute_names_.find(k);
        if (it == attribute_names_.end()) out[k] = std::move(v);
        else if (it->second) out[*it->second] = std::move(v);
    }
    a = std::move(out);
}

std::string SignalNames::arg_name(const std::string& attribute) const {
    const auto it = arg_names_.find(attribute);
    if (it != arg_names_.end()) return it->second;
    const auto prefix = engine_ + ".";
    return attribute.rfind(prefix, 0) == 0 ? attribute.substr(prefix.size()) : attribute;
}

const std::string& SignalNames::args_key() {
    static const std::string key = "gen_ai.server.args";
    return key;
}

}  // namespace gitm
