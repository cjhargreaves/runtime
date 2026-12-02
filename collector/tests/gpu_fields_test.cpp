#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <set>

#include "gpu_fields.h"

namespace {

gitm::FieldTable shipped() {
    return gitm::FieldTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "dcgm_fields.json");
}

std::filesystem::path write_temp(const std::string& name, const std::string& body) {
    const auto p = std::filesystem::temp_directory_path() / name;
    std::ofstream(p) << body;
    return p;
}

}  // namespace

TEST_CASE("the shipped table has the 29 fields: the collector v1 spec, Andrew's final tier-2 set, FB used, the health fields and the NVLink 5 errors") {
    const auto t = shipped();
    REQUIRE(t.fields().size() == 29);

    std::set<std::uint32_t> ids;
    for (const auto& f : t.fields()) ids.insert(f.id);
    REQUIRE(ids.size() == 29);

    // The IDs the spec spells out.
    for (const std::uint32_t id : {100u, 112u, 203u, 155u, 150u, 140u, 311u, 310u, 1420u, 1421u, 1422u, 1423u, 1424u, 1011u, 1012u})
        REQUIRE(ids.count(id) == 1);
    REQUIRE(ids.count(1001u) == 1);  // GR engine active, added from Andrew's final tier-2 set
    REQUIRE(ids.count(252u) == 1);   // FB used, added for ENG-239 Step 2
    // Health fields for ENG-239 Step 3, ids checked against DCGM 4.7.1's dcgm_fields.h.
    for (const std::uint32_t id : {230u, 393u, 394u, 395u, 396u, 497u}) REQUIRE(ids.count(id) == 1);
    // NVLink error totals the H200 leaves blank (job 820, dcgmi dmon).
    for (const std::uint32_t id : {409u, 419u, 429u, 439u}) REQUIRE(ids.count(id) == 0);
}

TEST_CASE("the four profiling fields are present as gauges, and SM occupancy is not collected") {
    const auto t = shipped();
    std::set<std::string> gauge_keys;
    for (const auto& f : t.fields())
        if (f.shape == gitm::GpuShape::Gauge) gauge_keys.insert(f.core_key);
    for (const char* k : {"hw.gpu.graphics_engine.active", "hw.gpu.sm.active", "hw.gpu.tensor_pipe.active", "hw.gpu.dram.active"})
        REQUIRE(gauge_keys.count(k) == 1);
    // Andrew's final set drops SM occupancy: on Hopper it tracks kernel choice, not a resource limit.
    REQUIRE(gauge_keys.count("hw.gpu.sm.occupancy") == 0);
    REQUIRE(t.ids().size() == t.fields().size());
    for (const auto id : t.ids()) REQUIRE(id != 1003);
}

TEST_CASE("ECC and throttle-time fields are counters, and each throttle field is named by its reason") {
    const auto t = shipped();
    int throttle = 0;
    std::set<std::string> reasons;
    for (const auto& f : t.fields()) {
        if (f.core_key == "hw.errors")
            REQUIRE(f.shape == gitm::GpuShape::Counter);
        if (f.core_key == "hw.gpu.throttle.time") {
            ++throttle;
            REQUIRE(f.shape == gitm::GpuShape::Counter);
            reasons.insert(f.attributes.at("hw.gpu.throttle.reason"));
        }
    }
    REQUIRE(throttle == 5);
    // The names come from DCGM 4.7.0's DCGM_FI_DEV_CLOCKS_EVENT_REASON_*_NS fields 1420-1424.
    REQUIRE(reasons == std::set<std::string>{"sw_power_cap", "sync_boost", "sw_thermal_slowdown",
                                             "hw_thermal_slowdown", "hw_power_brake_slowdown"});
}

TEST_CASE("NVLink tx and rx are per-GPU totals: GPU-entity gauges read every tick, with no link entities") {
    const auto t = shipped();
    REQUIRE(t.ids(gitm::GpuEntity::Link).empty());  // Andrew's final set: totals per GPU, not per link
    REQUIRE(t.ids(gitm::GpuEntity::Gpu).size() == 29);
    int nvlink = 0;
    for (const auto& f : t.fields()) {
        REQUIRE(f.entity == gitm::GpuEntity::Gpu);
        // Everything is stored on every tick except the health gauges, which rarely change.
        const bool health_gauge = f.id == 230 || f.id == 395 || f.id == 396;
        REQUIRE(f.every == (health_gauge ? 30 : 1));
        if (f.id == 1011 || f.id == 1012) REQUIRE(f.core_key == "hw.gpu.nvlink.throughput");
        if (f.id == 1011) REQUIRE(f.attributes.at("network.io.direction") == "transmit");
        if (f.id == 1012) REQUIRE(f.attributes.at("network.io.direction") == "receive");
        if (f.id == 1011 || f.id == 1012) {
            REQUIRE(f.shape == gitm::GpuShape::Gauge);
            ++nvlink;
        }
    }
    REQUIRE(nvlink == 2);
}

TEST_CASE("'every' and 'entity' load, and bad values are rejected") {
    const auto t = gitm::FieldTable::load(write_temp(
        "gpu_every.json", R"({"fields":[{"id":1,"core_key":"a","shape":"gauge","every":5,"entity":"link"}]})"));
    REQUIRE(t.fields()[0].every == 5);
    REQUIRE(t.fields()[0].entity == gitm::GpuEntity::Link);
    REQUIRE_THROWS(gitm::FieldTable::load(
        write_temp("gpu_every0.json", R"({"fields":[{"id":1,"core_key":"a","shape":"gauge","every":0}]})")));
    REQUIRE_THROWS(gitm::FieldTable::load(
        write_temp("gpu_entity.json", R"({"fields":[{"id":1,"core_key":"a","shape":"gauge","entity":"switch"}]})")));
}

TEST_CASE("ids() lists every field once") {
    const auto t = shipped();
    REQUIRE(t.ids().size() == t.fields().size());
}

TEST_CASE("a duplicate id, an unknown shape, or a missing file is rejected") {
    REQUIRE_THROWS(gitm::FieldTable::load(write_temp(
        "gpu_dup.json", R"({"fields":[{"id":1,"core_key":"a","shape":"gauge"},{"id":1,"core_key":"b","shape":"gauge"}]})")));
    REQUIRE_THROWS(gitm::FieldTable::load(
        write_temp("gpu_shape.json", R"({"fields":[{"id":1,"core_key":"a","shape":"histogram"}]})")));
    REQUIRE_THROWS(gitm::FieldTable::load("/nonexistent/gpu.json"));
}

TEST_CASE("row-remap counts and hardware errors are counters; hw.errors rows are named by error.type") {
    const auto t = shipped();
    std::set<std::string> kinds;
    for (const auto& f : t.fields()) {
        if (f.core_key == "hw.gpu.memory.row_remap")
            REQUIRE(f.shape == gitm::GpuShape::Counter);
        if (f.core_key == "hw.gpu.xid.last" || f.core_key == "hw.gpu.memory.row_remap.failed" ||
            f.core_key == "hw.gpu.memory.row_remap.pending")
            REQUIRE(f.shape == gitm::GpuShape::Gauge);
        if (f.core_key == "hw.errors") {
            REQUIRE(f.shape == gitm::GpuShape::Counter);
            REQUIRE(f.attributes.at("hw.type") == "gpu");
            kinds.insert(f.attributes.at("error.type"));
        }
    }
    // NVLink 4 reports a CRC total; NVLink 5 splits link errors into three totals (blank on the other).
    REQUIRE(kinds == std::set<std::string>{"ecc_volatile_sbe", "ecc_volatile_dbe", "nvlink_crc", "nvlink_rx_malformed",
                                           "nvlink_rx_symbol", "nvlink_effective"});
}
