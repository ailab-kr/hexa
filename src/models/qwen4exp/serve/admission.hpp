// src/models/qwen4exp/serve/admission.hpp - how far a request's KV may take the expert cache down.
//
// The cache never goes below the slots a 256-token prompt chunk needs, so any prompt can be read.  A read admitted
// beside other slots' cells that leaves the cache only that floor reads in chunks of 256 tokens on CUDA0 alone (the
// layer split reads chunks of kSplitMinChunk and more), several times slower, while the slots beside it starve behind
// it; those slots end and give their cells back, so the read waits for room instead.  Nothing here reads engine state.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// The smallest chunk the prompt split reads across the cards: a part whose chunk is below it is read on CUDA0 alone.
constexpr int64_t kSplitMinChunk = 4096;

/// A replay run can spend a fixed number of the startup plan's 32 MiB buckets. Never
/// raise the available budget to match a previous run, even when the shortfall is small.
inline int64_t replay_headroom_bytes(double mib, int64_t available) {
    if (!std::isfinite(mib) || mib < 32 || mib > (double) (available >> 20) || std::fmod(mib, 32.0) != 0.0)
        return -1;
    return (int64_t) mib << 20;
}

/// The slots the cache keeps for a fit that backs `new_cells` more cells of KV beside `peers` other slots that hold cells.
/// `floor`: the cache's floor for any prompt; `split_floor`: the slots of a chunk of kSplitMinChunk (0 without a layer
/// split); `read_cells`: the new cells from which the fit is a read's (a window's grow backs a few more than its slot holds).
inline int64_t admission_floor_slots(int64_t floor, int64_t split_floor, int64_t new_cells, int64_t read_cells, int peers) {
    return peers > 0 && new_cells >= read_cells ? std::max(floor, split_floor) : floor;
}

}  // namespace basalt::models::qwen4exp::serve
