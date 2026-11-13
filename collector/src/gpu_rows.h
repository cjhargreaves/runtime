#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "db.h"
#include "gpu_fields.h"
#include "gpu_source.h"
#include "window.h"

namespace gitm {

// Turns GPU readings into metrics rows: gauges on every tick, counter deltas at window
// close. The `fields` table must outlive this object. Pure logic, like WindowAggregator.
class GpuRowBuilder {
public:
    GpuRowBuilder(const FieldTable& fields, std::string host_name);

    // Call once per tick. A gauge field with `every` > 1 is stored only on every Nth call.
    void gauges(const std::vector<GpuReading>& readings, TimePoint now, std::vector<MetricRow>& out);

    // Called when a window opens. A null reading (the poll failed) leaves the window with no
    // baseline, so it gets no counter deltas rather than deltas measured from zero.
    void capture_baseline(const std::vector<GpuReading>* readings);

    // Call once per tick with the readings. True if any counter is lower than at the previous call
    // (a driver reload or GPU reset), so the caller can end the window instead of storing a delta
    // that mixes two lifetimes.
    bool counters_reset(const std::vector<GpuReading>& readings);

    // Called when a window closes. Writes nothing without a baseline or without readings.
    void deltas(const std::vector<GpuReading>* readings, TimePoint now, std::vector<MetricRow>& out) const;

private:
    static std::uint64_t series_key(const GpuReading& r);
    MetricRow make_row(const FieldSpec& spec, const GpuReading& r, double value, TimePoint ts) const;

    std::string host_name_;
    std::unordered_map<std::uint32_t, const FieldSpec*> by_id_;
    std::unordered_map<std::uint64_t, double> baseline_;
    std::unordered_map<std::uint64_t, double> last_;  // counter values at the previous call to counters_reset
    bool baseline_valid_ = false;
    std::uint64_t ticks_ = 0;
};

}  // namespace gitm
