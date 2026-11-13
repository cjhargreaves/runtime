#pragma once

#ifdef GITM_WITH_DCGM

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpu_source.h"

namespace gitm {

// Reads GPU fields from a running nv-hostengine through the DCGM C API. Per-GPU fields are read
// on GPU entities; per-link fields (NVLink tx/rx, 1011/1012) are read on link entities
// (DCGM_FE_LINK), one per link that is up or down on each GPU. Built only with
// -DGITM_WITH_DCGM=ON, on a machine with the DCGM libraries and headers.
class DcgmGpuSource : public GpuSource {
public:
    // `update_freq_us` is how often the host engine refreshes the watched fields.
    DcgmGpuSource(std::vector<std::uint32_t> gpu_field_ids, std::vector<std::uint32_t> link_field_ids,
                  std::string host, long long update_freq_us);
    ~DcgmGpuSource() override;

    // Connects, discovers the GPUs and links, and starts the watches. False sets last_error().
    bool init();

    bool read(std::vector<GpuReading>& out) override;
    // Drops the connection and the groups, then connects again and restores the watches: for a
    // host engine that restarted, which takes them with it. False sets last_error().
    bool reconnect() override;
    std::string last_error() const override { return error_; }

    int device_count() const;
    int link_count() const;

private:
    bool setup();
    void release();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string error_;
};

}  // namespace gitm

#endif  // GITM_WITH_DCGM
