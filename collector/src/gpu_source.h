#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace gitm {

// One value of one DCGM field for one GPU (and one NVLink, for per-link fields).
struct GpuReading {
    int device;
    std::optional<int> link;
    std::uint32_t field_id;
    double value;
};

// Where GPU readings come from. The real implementation (DCGM C API) needs the DCGM
// libraries and a GPU, so it only builds and runs on the node; FakeGpuSource stands in
// everywhere else. `out` is the caller's buffer, reused across ticks.
class GpuSource {
public:
    virtual ~GpuSource() = default;
    virtual bool read(std::vector<GpuReading>& out) = 0;  // false on failure; out is then unspecified
    virtual std::string last_error() const { return {}; }
    // Tries to restore a source whose reads keep failing (the host engine behind it restarted).
    // True when it is usable again. The default cannot recover.
    virtual bool reconnect() { return false; }
};

// Deterministic readings for tests and for exercising the pipeline on a machine with no GPU.
// Gauges move a little each call; counters only grow (the first throttle-time field by a
// fixed step per call, everything else stays 0). `field_ids` are read once per device;
// `link_field_ids` are read once per link of each device (H200 has 18 links per GPU).
class FakeGpuSource : public GpuSource {
public:
    FakeGpuSource(int devices, std::vector<std::uint32_t> field_ids, std::vector<std::uint32_t> link_field_ids = {},
                  int links_per_device = 18);
    bool read(std::vector<GpuReading>& out) override;

private:
    int devices_;
    std::vector<std::uint32_t> field_ids_;
    std::vector<std::uint32_t> link_field_ids_;
    int links_;
    std::uint64_t calls_ = 0;
};

}  // namespace gitm
