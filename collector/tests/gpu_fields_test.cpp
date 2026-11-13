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

TEST_CASE("the shipped table has the 19 fields the collector v1 spec and Andrew's final tier-2 set ask for") {
    const auto t = shipped();
    REQUIRE(t.fields().size() == 19);

    std::set<std::uint32_t> ids;
    for (const auto& f : t.fields()) ids.insert(f.id);
    REQUIRE(ids.size() == 19);

    // The IDs the spec spells out.
    for (const std::uint32_t id : {100u, 112u, 203u, 155u, 150u, 140u, 311u, 310u, 1420u, 1421u, 1422u, 1423u, 1424u, 1011u, 1012u})
        REQUIRE(ids.count(id) == 1);
    REQUIRE(ids.count(1001u) == 1);  // GR engine active, added from Andrew's final tier-2 set
}

TEST_CASE("the four profiling fields are present as gauges, and SM occupancy is not collected") {
    const auto t = shipped();
    std::set<std::string> gauge_keys;
    for (const auto& f : t.fields())
        if (f.shape == gitm::GpuShape::Gauge) gauge_keys.insert(f.core_key);
    for (const char* k : {"nvidia.gr_engine_active", "nvidia.sm_active", "nvidia.tensor_pipe_active", "nvidia.dram_active"})
        REQUIRE(gauge_keys.count(k) == 1);
    // Andrew's final set drops SM occupancy: on Hopper it tracks kernel choice, not a resource limit.
    REQUIRE(gauge_keys.count("nvidia.sm_occupancy") == 0);
    REQUIRE(t.ids().size() == t.fields().size());
    for (const auto id : t.ids()) REQUIRE(id != 1003);
}

TEST_CASE("ECC and throttle-time fields are counters, and each throttle field is named by its reason") {
    const auto t = shipped();
    int throttle = 0;
    std::set<std::string> reasons;
    for (const auto& f : t.fields()) {
        if (f.core_key == "nvidia.ecc_volatile_sbe" || f.core_key == "nvidia.ecc_volatile_dbe")
            REQUIRE(f.shape == gitm::GpuShape::Counter);
        if (f.core_key == "nvidia.throttle_time") {
            ++throttle;
            REQUIRE(f.shape == gitm::GpuShape::Counter);
            reasons.insert(f.attributes.at("reason"));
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
    REQUIRE(t.ids(gitm::GpuEntity::Gpu).size() == 19);
    int nvlink = 0;
    for (const auto& f : t.fields()) {
        REQUIRE(f.entity == gitm::GpuEntity::Gpu);
        REQUIRE(f.every == 1);  // everything is stored on every tick
        if (f.id == 1011) REQUIRE(f.core_key == "nvidia.nvlink.tx_bytes_per_s");
        if (f.id == 1012) REQUIRE(f.core_key == "nvidia.nvlink.rx_bytes_per_s");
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
