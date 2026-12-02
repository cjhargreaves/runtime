#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace gitm {

// Gauges are stored as read on every tick. Counters are stored as the per-window delta.
enum class GpuShape { Gauge, Counter };

// What a field is read on. A Gpu field has one value per GPU; a Link field has one value per
// NVLink of each GPU (DCGM reads those on link entities, DCGM_FE_LINK).
enum class GpuEntity { Gpu, Link };

struct FieldSpec {
    std::uint32_t id;  // DCGM field id
    std::string core_key;
    GpuShape shape;
    GpuEntity entity = GpuEntity::Gpu;
    int every = 1;  // a gauge is stored on every Nth tick (1 = every tick); ignored for counters
    std::map<std::string, std::string> attributes;  // fixed attributes added to every row of this field
    double scale = 1;  // multiplies every stored value (gauge or delta), e.g. DCGM's percent to OTel's fraction
    std::string meaning;
};

// The set of DCGM fields the poller asks for, loaded from a data file so adding or
// renaming a field is a one-line edit there, not a C++ change.
class FieldTable {
public:
    // Throws std::runtime_error on an unreadable file, an unknown shape, or a duplicate id.
    static FieldTable load(const std::filesystem::path& file);

    const std::vector<FieldSpec>& fields() const { return fields_; }
    std::vector<std::uint32_t> ids() const;                // every field
    std::vector<std::uint32_t> ids(GpuEntity entity) const;  // only the fields read on that entity

private:
    std::vector<FieldSpec> fields_;
};

}  // namespace gitm
