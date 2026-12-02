#include "gpu_fields.h"

#include <fstream>
#include <set>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace gitm {

FieldTable FieldTable::load(const std::filesystem::path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("gpu fields: cannot open " + file.string());
    const auto doc = nlohmann::json::parse(in);

    FieldTable table;
    std::set<std::uint32_t> seen;
    for (const auto& f : doc.at("fields")) {
        FieldSpec spec;
        spec.id = f.at("id").get<std::uint32_t>();
        spec.core_key = f.at("core_key").get<std::string>();
        const auto shape = f.at("shape").get<std::string>();
        if (shape == "gauge") spec.shape = GpuShape::Gauge;
        else if (shape == "counter") spec.shape = GpuShape::Counter;
        else throw std::runtime_error("gpu fields: unknown shape '" + shape + "'");
        if (f.contains("entity")) {
            const auto entity = f.at("entity").get<std::string>();
            if (entity == "gpu") spec.entity = GpuEntity::Gpu;
            else if (entity == "link") spec.entity = GpuEntity::Link;
            else throw std::runtime_error("gpu fields: unknown entity '" + entity + "'");
        }
        if (f.contains("every")) {
            spec.every = f.at("every").get<int>();
            if (spec.every < 1) throw std::runtime_error("gpu fields: 'every' must be at least 1");
        }
        if (f.contains("attributes")) spec.attributes = f.at("attributes").get<std::map<std::string, std::string>>();
        if (f.contains("scale")) spec.scale = f.at("scale").get<double>();
        if (f.contains("meaning")) spec.meaning = f.at("meaning").get<std::string>();
        if (!seen.insert(spec.id).second)
            throw std::runtime_error("gpu fields: id " + std::to_string(spec.id) + " listed twice");
        table.fields_.push_back(std::move(spec));
    }
    return table;
}

std::vector<std::uint32_t> FieldTable::ids(GpuEntity entity) const {
    std::vector<std::uint32_t> out;
    for (const auto& f : fields_)
        if (f.entity == entity) out.push_back(f.id);
    return out;
}

std::vector<std::uint32_t> FieldTable::ids() const {
    std::vector<std::uint32_t> out;
    out.reserve(fields_.size());
    for (const auto& f : fields_) out.push_back(f.id);
    return out;
}

}  // namespace gitm
