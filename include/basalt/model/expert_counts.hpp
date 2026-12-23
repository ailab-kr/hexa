// Cumulative expert work shared by model sessions and per-slot accounting.
#pragma once

#include <cstdint>

namespace basalt::model {

struct ExpertCounts {
    int64_t hits = 0, lookups = 0, offloaded = 0, files = 0, peer = 0;
    // Optional CPU verify work. Several entries can reuse one job's packed expert.
    int64_t cpu_jobs = 0, cpu_entries = 0, cpu_blob_bytes = 0;
};

}  // namespace basalt::model
