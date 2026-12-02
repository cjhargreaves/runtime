#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <set>

#include "aggregator.h"
#include "gpu_fields.h"
#include "gpu_rows.h"
#include "gpu_source.h"

using namespace std::chrono_literals;
using gitm::GpuReading;
using gitm::GpuRowBuilder;
using gitm::MetricRow;
using gitm::TimePoint;

namespace {

const TimePoint t0{};

gitm::FieldTable shipped() {
    return gitm::FieldTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "dcgm_fields.json");
}

std::vector<const MetricRow*> rows_for(const std::vector<MetricRow>& rows, const std::string& key) {
    std::vector<const MetricRow*> out;
    for (const auto& r : rows)
        if (r.key == key) out.push_back(&r);
    return out;
}

// Rows of `key` whose attribute `name` is `value` (keys shared by several fields, e.g. hw.errors).
std::vector<const MetricRow*> rows_for(const std::vector<MetricRow>& rows, const std::string& key, const std::string& name,
                                       const std::string& value) {
    std::vector<const MetricRow*> out;
    for (const auto* r : rows_for(rows, key))
        if (r->attributes.count(name) && r->attributes.at(name) == value) out.push_back(r);
    return out;
}

std::vector<GpuReading> readings(gitm::FakeGpuSource& src) {
    std::vector<GpuReading> out;
    REQUIRE(src.read(out));
    return out;
}

}  // namespace

TEST_CASE("gauges: one row per device per gauge field, counters excluded") {
    const auto fields = shipped();
    GpuRowBuilder b(fields, "host");
    gitm::FakeGpuSource src(8, fields.ids(gitm::GpuEntity::Gpu));

    std::vector<MetricRow> rows;
    b.gauges(readings(src), t0, rows);

    const auto util = rows_for(rows, "hw.gpu.utilization");
    REQUIRE(util.size() == 8);
    for (int d = 0; d < 8; ++d) REQUIRE(util[d]->device_id == d);
    REQUIRE(util[0]->host_name == "host");
    REQUIRE(util[0]->sample_ts == t0);
    REQUIRE_FALSE(util[0]->link_id.has_value());

    REQUIRE(rows_for(rows, "hw.gpu.sm.active").size() == 8);
    REQUIRE(rows_for(rows, "hw.gpu.throttle.time").empty());      // counters are not gauge rows
    REQUIRE(rows_for(rows, "hw.errors", "error.type", "ecc_volatile_sbe").empty());
}

TEST_CASE("deltas: counters are measured from the window's opening readings") {
    const auto fields = shipped();
    GpuRowBuilder b(fields, "host");
    gitm::FakeGpuSource src(2, fields.ids(gitm::GpuEntity::Gpu));

    const auto open = readings(src);  // call 1: throttle_time(1420) = 1,000,000
    b.capture_baseline(&open);
    readings(src);
    readings(src);
    const auto close = readings(src);  // call 4: 4,000,000

    std::vector<MetricRow> rows;
    b.deltas(&close, t0 + 20s, rows);

    const auto throttle = rows_for(rows, "hw.gpu.throttle.time");
    REQUIRE(throttle.size() == 10);  // 5 reason fields x 2 devices
    int moved = 0;
    for (const auto* r : throttle) {
        REQUIRE(r->sample_ts == t0 + 20s);
        if (r->attributes.at("hw.gpu.throttle.reason") == "sw_power_cap") {
            REQUIRE(r->value == 3'000'000);
            ++moved;
        } else {
            REQUIRE(r->value == 0);
        }
    }
    REQUIRE(moved == 2);
    REQUIRE(rows_for(rows, "hw.errors", "error.type", "ecc_volatile_dbe").size() == 2);
    REQUIRE(rows_for(rows, "hw.gpu.utilization").empty());  // gauges are not delta rows
}

TEST_CASE("a counter that goes down is treated as a reset") {
    const auto fields = shipped();
    GpuRowBuilder b(fields, "host");
    const std::vector<GpuReading> open{{0, std::nullopt, 310, 100}};
    const std::vector<GpuReading> close{{0, std::nullopt, 310, 7}};
    b.capture_baseline(&open);
    std::vector<MetricRow> rows;
    b.deltas(&close, t0, rows);
    REQUIRE(rows.size() == 1);
    REQUIRE(rows[0].value == 7);
}

TEST_CASE("a counter with no opening reading gets no delta, not its lifetime total") {
    const auto fields = shipped();
    GpuRowBuilder b(fields, "host");
    // Device 0 read both counters when the window opened; device 1's 310 was blank then.
    const std::vector<GpuReading> open{{0, std::nullopt, 310, 100}, {0, std::nullopt, 311, 5}, {1, std::nullopt, 311, 9}};
    const std::vector<GpuReading> close{{0, std::nullopt, 310, 130}, {0, std::nullopt, 311, 5},
                                        {1, std::nullopt, 310, 4'000'000}, {1, std::nullopt, 311, 9}};
    b.capture_baseline(&open);
    std::vector<MetricRow> rows;
    b.deltas(&close, t0, rows);
    REQUIRE(rows.size() == 3);  // device 1's 310 has no baseline, so no row
    for (const auto& r : rows) REQUIRE(r.value < 1000);
}

TEST_CASE("no baseline or no closing readings means no deltas, never deltas from zero") {
    const auto fields = shipped();
    gitm::FakeGpuSource src(2, fields.ids(gitm::GpuEntity::Gpu));
    const auto now = readings(src);

    GpuRowBuilder missing_baseline(fields, "host");
    missing_baseline.capture_baseline(nullptr);  // the poll failed when the window opened
    std::vector<MetricRow> rows;
    missing_baseline.deltas(&now, t0, rows);
    REQUIRE(rows.empty());

    GpuRowBuilder missing_close(fields, "host");
    missing_close.capture_baseline(&now);
    missing_close.deltas(nullptr, t0, rows);  // the poll failed when the window closed
    REQUIRE(rows.empty());
}

TEST_CASE("per-link readings keep their link index and stay separate series") {
    const auto path = std::filesystem::temp_directory_path() / "gpu_link.json";
    std::ofstream(path) << R"({"fields":[
        {"id":9001,"core_key":"nvidia.nvlink.tx_bytes","shape":"counter"},
        {"id":9002,"core_key":"nvidia.nvlink.rate","shape":"gauge"}]})";
    const auto fields = gitm::FieldTable::load(path);
    GpuRowBuilder b(fields, "host");

    const std::vector<GpuReading> open{{0, 0, 9001, 100}, {0, 1, 9001, 200}};
    const std::vector<GpuReading> close{{0, 0, 9001, 150}, {0, 1, 9001, 260}};
    b.capture_baseline(&open);
    std::vector<MetricRow> rows;
    b.deltas(&close, t0, rows);
    REQUIRE(rows.size() == 2);
    REQUIRE(rows[0].link_id == 0);
    REQUIRE(rows[0].value == 50);
    REQUIRE(rows[1].link_id == 1);
    REQUIRE(rows[1].value == 60);

    std::vector<MetricRow> gauges;
    b.gauges({{3, 7, 9002, 1.5}}, t0, gauges);
    REQUIRE(gauges.size() == 1);
    REQUIRE(gauges[0].device_id == 3);
    REQUIRE(gauges[0].link_id == 7);
}

TEST_CASE("NVLink: one tx and one rx total row per device, with no link") {
    const auto fields = shipped();
    GpuRowBuilder b(fields, "host");
    gitm::FakeGpuSource src(8, fields.ids(gitm::GpuEntity::Gpu), fields.ids(gitm::GpuEntity::Link));

    std::vector<MetricRow> rows;
    b.gauges(readings(src), t0, rows);

    const auto tx = rows_for(rows, "hw.gpu.nvlink.throughput", "network.io.direction", "transmit");
    const auto rx = rows_for(rows, "hw.gpu.nvlink.throughput", "network.io.direction", "receive");
    REQUIRE(tx.size() == 8);
    REQUIRE(rx.size() == 8);

    std::set<int> devices;
    for (const auto* r : tx) {
        REQUIRE(r->device_id.has_value());
        REQUIRE_FALSE(r->link_id.has_value());
        devices.insert(*r->device_id);
    }
    REQUIRE(devices.size() == 8);
}

TEST_CASE("a gauge with every=N is stored on every Nth tick, others every tick") {
    const auto path = std::filesystem::temp_directory_path() / "gpu_every_rows.json";
    std::ofstream(path) << R"({"fields":[
        {"id":7,"core_key":"slow","shape":"gauge","every":3},
        {"id":8,"core_key":"fast","shape":"gauge"}]})";
    const auto fields = gitm::FieldTable::load(path);
    GpuRowBuilder b(fields, "host");
    const std::vector<GpuReading> tick{{0, std::nullopt, 7, 1.0}, {0, std::nullopt, 8, 2.0}};

    int slow = 0;
    int fast = 0;
    for (int i = 0; i < 6; ++i) {
        std::vector<MetricRow> rows;
        b.gauges(tick, t0 + std::chrono::seconds(i), rows);
        slow += static_cast<int>(rows_for(rows, "slow").size());
        fast += static_cast<int>(rows_for(rows, "fast").size());
        if (i == 0 || i == 3) REQUIRE(rows_for(rows, "slow").size() == 1);
        else REQUIRE(rows_for(rows, "slow").empty());
    }
    REQUIRE(slow == 2);  // ticks 0 and 3
    REQUIRE(fast == 6);
}

TEST_CASE("readings for a field that is not in the table are ignored") {
    const auto fields = shipped();
    GpuRowBuilder b(fields, "host");
    std::vector<MetricRow> rows;
    b.gauges({{0, std::nullopt, 424242, 1.0}}, t0, rows);
    REQUIRE(rows.empty());
}

// ---- through the aggregator, with the same windows as the vLLM rows --------------------

namespace {

std::vector<gitm::Sample> vllm_samples() {
    return gitm::parse_exposition("vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 3\n").samples;
}

}  // namespace

TEST_CASE("GPU rows join the vLLM windows: gauges every tick, deltas at the boundary") {
    const auto aliases = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    const auto fields = shipped();
    gitm::FakeGpuSource src(2, fields.ids(gitm::GpuEntity::Gpu));
    gitm::WindowAggregator agg(aliases, "host", 3s, 1s, &fields);

    auto r1 = readings(src);
    const auto first = agg.on_scrape(vllm_samples(), t0, &r1);
    REQUIRE(rows_for(first[0].rows, "hw.gpu.utilization").size() == 2);
    REQUIRE(rows_for(first[0].rows, "vllm.num_requests_running").size() == 1);  // same batch, same window

    auto r2 = readings(src);
    agg.on_scrape(vllm_samples(), t0 + 1s, &r2);
    auto r3 = readings(src);
    agg.on_scrape(vllm_samples(), t0 + 2s, &r3);
    auto r4 = readings(src);
    const auto boundary = agg.on_scrape(vllm_samples(), t0 + 3s, &r4);

    REQUIRE(boundary.size() == 2);
    const auto moved = rows_for(boundary[0].rows, "hw.gpu.throttle.time");
    REQUIRE(moved.size() == 10);
    for (const auto* r : moved)
        if (r->attributes.at("hw.gpu.throttle.reason") == "sw_power_cap") REQUIRE(r->value == 3'000'000);
    REQUIRE(rows_for(boundary[1].rows, "hw.gpu.utilization").size() == 2);  // the new window's first gauges
}

TEST_CASE("a GPU counter that goes down closes the window without deltas") {
    const auto aliases = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    const auto fields = shipped();
    gitm::WindowAggregator agg(aliases, "host", 120s, 1s, &fields);
    // ECC single-bit errors (310) on device 0: 100, then 7 after a driver reload.
    std::vector<GpuReading> before{{0, std::nullopt, 310, 100}};
    std::vector<GpuReading> mid{{0, std::nullopt, 310, 104}};
    std::vector<GpuReading> after{{0, std::nullopt, 310, 7}};
    agg.on_scrape(vllm_samples(), t0, &before);
    agg.on_scrape(vllm_samples(), t0 + 1s, &mid);
    const auto batches = agg.on_scrape(vllm_samples(), t0 + 2s, &after);
    REQUIRE(agg.resets_detected() == 1);
    REQUIRE(batches[0].closed_at.has_value());
    const auto ecc = rows_for(batches[0].rows, "hw.errors", "error.type", "ecc_volatile_sbe");
    REQUIRE(ecc.size() == 1);
    REQUIRE(ecc[0]->value == 4);  // 104 - 100, read before the reset and not mixed with the 7
}

TEST_CASE("a GPU reset seen by the final read closes the window at the last good scrape, even when the engine scrape failed") {
    const auto aliases = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    const auto fields = shipped();
    gitm::WindowAggregator agg(aliases, "host", 120s, 1s, &fields);
    std::vector<GpuReading> before{{0, std::nullopt, 310, 100}};
    std::vector<GpuReading> mid{{0, std::nullopt, 310, 104}};
    std::vector<GpuReading> after{{0, std::nullopt, 310, 7}};
    agg.on_scrape(vllm_samples(), t0, &before);
    agg.on_scrape(vllm_samples(), t0 + 1s, &mid);
    const auto closing = agg.close(nullptr, t0 + 5s, &after);  // the engine's last scrape failed; the GPU read did not
    REQUIRE(closing.has_value());
    REQUIRE(agg.resets_detected() == 1);
    REQUIRE(closing->closed_at == t0 + 2s);  // one tick after the last good scrape, not at shutdown
    const auto ecc = rows_for(closing->rows, "hw.errors", "error.type", "ecc_volatile_sbe");
    REQUIRE(ecc.size() == 1);
    REQUIRE(ecc[0]->value == 4);
}

TEST_CASE("counters_reset compares with the previous call, not the window's opening readings") {
    const auto fields = shipped();
    GpuRowBuilder b(fields, "host");
    REQUIRE_FALSE(b.counters_reset({{0, std::nullopt, 310, 100}}));
    REQUIRE_FALSE(b.counters_reset({{0, std::nullopt, 310, 150}}));
    REQUIRE(b.counters_reset({{0, std::nullopt, 310, 5}}));
    REQUIRE_FALSE(b.counters_reset({{0, std::nullopt, 310, 120}}));  // rising again is normal
}

TEST_CASE("a failed GPU poll leaves gauges missing and that window without GPU deltas") {
    const auto aliases = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    const auto fields = shipped();
    gitm::FakeGpuSource src(2, fields.ids(gitm::GpuEntity::Gpu));
    gitm::WindowAggregator agg(aliases, "host", 3s, 1s, &fields);

    auto r1 = readings(src);
    agg.on_scrape(vllm_samples(), t0, &r1);
    const auto no_gpu = agg.on_scrape(vllm_samples(), t0 + 1s, nullptr);  // poll failed this tick
    REQUIRE(rows_for(no_gpu[0].rows, "hw.gpu.utilization").empty());
    REQUIRE(rows_for(no_gpu[0].rows, "vllm.num_requests_running").size() == 1);  // vLLM side unaffected

    // The poll failed again at the boundary: the closing batch has no GPU deltas, and the
    // next window has no baseline, so it gets none either.
    const auto boundary = agg.on_scrape(vllm_samples(), t0 + 3s, nullptr);
    REQUIRE(rows_for(boundary[0].rows, "hw.gpu.throttle.time").empty());
    auto later = readings(src);
    const auto next_boundary = agg.on_scrape(vllm_samples(), t0 + 6s, &later);
    REQUIRE(rows_for(next_boundary[0].rows, "hw.gpu.throttle.time").empty());
}

TEST_CASE("with no engine, GPU reads alone open and close windows, which name no engine") {
    const auto fields = shipped();
    const auto none = gitm::AliasTable::none();
    gitm::FakeGpuSource src(2, fields.ids());
    gitm::WindowAggregator agg(none, "host", 120s, 1s, &fields);
    const std::vector<gitm::Sample> no_samples;

    auto r0 = readings(src);
    const auto first = agg.on_scrape(no_samples, t0, &r0);
    REQUIRE(first.size() == 1);
    REQUIRE(rows_for(first[0].rows, "hw.gpu.utilization").size() == 2);  // one per device
    REQUIRE(first[0].source.has_value());
    REQUIRE(first[0].source->engine_name.empty());
    REQUIRE(first[0].source->model_name.empty());

    auto r1 = readings(src);
    const auto boundary = agg.on_scrape(no_samples, t0 + 120s, &r1);
    REQUIRE(boundary.size() == 2);  // the closing batch, then the new window's gauges
    REQUIRE(boundary[0].coverage.has_value());
    REQUIRE(rows_for(boundary[0].rows, "hw.gpu.throttle.time").size() == 2 * 5);  // a delta per device and reason

    auto r2 = readings(src);
    const auto closing = agg.close(nullptr, t0 + 130s, &r2);  // no engine scrape, the GPU read still gives deltas
    REQUIRE(closing.has_value());
    REQUIRE_FALSE(rows_for(closing->rows, "hw.gpu.throttle.time").empty());
}

TEST_CASE("without a field table the aggregator behaves exactly as before") {
    const auto aliases = gitm::AliasTable::load(std::filesystem::path(COLLECTOR_DATA_DIR) / "vllm_aliases.json");
    gitm::WindowAggregator agg(aliases, "host", 3s, 1s);  // no GPU fields
    const std::vector<GpuReading> stray{{0, std::nullopt, 203, 99}};
    const auto batches = agg.on_scrape(vllm_samples(), t0, &stray);
    REQUIRE(rows_for(batches[0].rows, "hw.gpu.utilization").empty());
}

TEST_CASE("utilization and memory used are stored in OTel's units: a fraction and bytes") {
    const auto fields = shipped();
    GpuRowBuilder b(fields, "host");
    std::vector<MetricRow> rows;
    b.gauges({{0, std::nullopt, 203, 85}, {0, std::nullopt, 252, 1000}, {0, std::nullopt, 155, 500}}, t0, rows);
    REQUIRE(rows_for(rows, "hw.gpu.utilization")[0]->value == 0.85);       // DCGM's 85 percent
    REQUIRE(rows_for(rows, "hw.gpu.memory.usage")[0]->value == 1048576000);  // DCGM's 1000 MiB
    REQUIRE(rows_for(rows, "hw.power")[0]->value == 500);                    // no scale
}
