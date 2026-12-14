#pragma once

#include <cstdint>
#include <cstdio>

namespace basalt::models::qwen4exp::engine_local {

// One binary record per token and layer, including speculative rows.
// A verify window has no host weights. The profile reader treats zeros as unit weights.
struct RoutingTrace {
    int64_t records = 0;
    bool failed = false;

    void write(std::FILE* file, int32_t layer, int64_t rows, int64_t k, const int32_t* ids, const float* weights) {
        static constexpr float zeros[64] = {};
        if (failed) return;
        if (k <= 0 || (!weights && k > 64)) {
            failed = true;
            return;
        }
        const int32_t header[] = {layer, static_cast<int32_t>(k)};
        const auto count = static_cast<std::size_t>(k);
        for (int64_t row = 0; row < rows; ++row) {
            if (std::fwrite(header, sizeof header, 1, file) != 1 ||
                std::fwrite(ids + row * k, sizeof(int32_t), count, file) != count ||
                std::fwrite(weights ? weights + row * k : zeros, sizeof(float), count, file) != count) {
                failed = true;
                return;
            }
            ++records;
        }
    }
};

}  // namespace basalt::models::qwen4exp::engine_local
