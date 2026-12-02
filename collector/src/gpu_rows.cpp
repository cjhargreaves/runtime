#include "gpu_rows.h"

namespace gitm {

GpuRowBuilder::GpuRowBuilder(const FieldTable& fields, std::string host_name) : host_name_(std::move(host_name)) {
    for (const auto& f : fields.fields()) by_id_.emplace(f.id, &f);
}

std::uint64_t GpuRowBuilder::series_key(const GpuReading& r) {
    const std::uint64_t link = r.link ? static_cast<std::uint64_t>(*r.link & 0xFFFF) : 0xFFFF;
    return (static_cast<std::uint64_t>(r.device & 0xFFFF) << 48) | (link << 32) | r.field_id;
}

MetricRow GpuRowBuilder::make_row(const FieldSpec& spec, const GpuReading& r, double value, TimePoint ts) const {
    MetricRow row;
    row.host_name = host_name_;
    row.sample_ts = ts;
    row.key = spec.core_key;
    row.device_id = r.device;
    row.link_id = r.link;
    row.value = value * spec.scale;
    row.attributes = spec.attributes;
    return row;
}

void GpuRowBuilder::gauges(const std::vector<GpuReading>& readings, TimePoint now, std::vector<MetricRow>& out) {
    const auto tick = ticks_++;
    for (const auto& r : readings) {
        const auto it = by_id_.find(r.field_id);
        if (it == by_id_.end() || it->second->shape != GpuShape::Gauge) continue;
        if (tick % static_cast<std::uint64_t>(it->second->every) != 0) continue;
        out.push_back(make_row(*it->second, r, r.value, now));
    }
}

bool GpuRowBuilder::counters_reset(const std::vector<GpuReading>& readings) {
    bool reset = false;
    for (const auto& r : readings) {
        const auto it = by_id_.find(r.field_id);
        if (it == by_id_.end() || it->second->shape != GpuShape::Counter) continue;
        const auto [last, inserted] = last_.try_emplace(series_key(r), r.value);
        if (inserted) continue;
        if (r.value < last->second) reset = true;
        last->second = r.value;
    }
    return reset;
}

void GpuRowBuilder::capture_baseline(const std::vector<GpuReading>* readings) {
    baseline_.clear();
    baseline_valid_ = readings != nullptr;
    if (!readings) return;
    for (const auto& r : *readings) {
        const auto it = by_id_.find(r.field_id);
        if (it != by_id_.end() && it->second->shape == GpuShape::Counter) baseline_[series_key(r)] = r.value;
    }
}

void GpuRowBuilder::deltas(const std::vector<GpuReading>* readings, TimePoint now, std::vector<MetricRow>& out) const {
    if (!readings || !baseline_valid_) return;
    for (const auto& r : *readings) {
        const auto it = by_id_.find(r.field_id);
        if (it == by_id_.end() || it->second->shape != GpuShape::Counter) continue;
        // A GPU series always exists; one with no opening reading was blank or failed at window open,
        // and its first value is a lifetime total, not this window's change. No delta, never from zero.
        const auto b = baseline_.find(series_key(r));
        if (b == baseline_.end()) continue;
        const double base = b->second;
        const double delta = r.value >= base ? r.value - base : r.value;  // went down: the driver or DCGM reset
        out.push_back(make_row(*it->second, r, delta, now));
    }
}

}  // namespace gitm
