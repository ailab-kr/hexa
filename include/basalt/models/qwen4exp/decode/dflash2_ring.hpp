#pragma once

#include "basalt/core/checkpoint_regions.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core {

// At a checkpoint only the committed prefix [pos - window, pos) belongs to the
// conversation. Skip speculative rows and old contents in the ring's spare cells.
inline void dflash2_ring_regions(std::vector<DeviceRegion>& out, uint16_t* plane, int64_t width,
                                  int64_t cap, int64_t window, int64_t pos) {
    if (pos <= 0) return;
    const int64_t count = std::min(window, pos);
    const int64_t start = (pos - count) % cap;
    const int64_t first = std::min(count, cap - start);
    out.push_back({plane + start * width, (size_t) (first * width) * sizeof(*plane)});
    if (first < count) out.push_back({plane, (size_t) ((count - first) * width) * sizeof(*plane)});
}

}  // namespace basalt::core
