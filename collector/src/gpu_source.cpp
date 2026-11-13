#include "gpu_source.h"

namespace gitm {

FakeGpuSource::FakeGpuSource(int devices, std::vector<std::uint32_t> field_ids,
                             std::vector<std::uint32_t> link_field_ids, int links_per_device)
    : devices_(devices),
      field_ids_(std::move(field_ids)),
      link_field_ids_(std::move(link_field_ids)),
      links_(links_per_device) {}

bool FakeGpuSource::read(std::vector<GpuReading>& out) {
    out.clear();
    const auto n = ++calls_;
    for (int d = 0; d < devices_; ++d) {
        for (const auto id : field_ids_) {
            double v = 0;
            switch (id) {
                case 100: v = 1980; break;                                    // SM clock
                case 203: v = 50 + static_cast<double>((d * 3 + n) % 40); break;  // utilization
                case 155: v = 300 + 10.0 * d; break;                          // power
                case 150: v = 40 + d; break;                                  // GPU temperature
                case 140: v = 45 + d; break;                                  // HBM temperature
                case 1420: v = 1'000'000.0 * static_cast<double>(n); break;   // the only counter that moves
                case 1002: v = 0.50 + 0.01 * d; break;
                case 1001: v = 0.60; break;
                case 1004: v = 0.20; break;
                case 1005: v = 0.40; break;
                default: v = 0; break;  // bitmask, ECC counters, other throttle fields
            }
            out.push_back({d, std::nullopt, id, v});
        }
        for (int link = 0; link < links_; ++link) {
            for (const auto id : link_field_ids_) {
                // tx (1011) a little above rx (1012), and each link a little apart from the next
                const double base = id == 1011 ? 2.0e9 : 1.5e9;
                out.push_back({d, link, id, base + 1.0e7 * link + 1.0e6 * static_cast<double>(n % 10)});
            }
        }
    }
    return true;
}

}  // namespace gitm
