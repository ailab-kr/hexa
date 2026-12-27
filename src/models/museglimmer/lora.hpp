// Fixed MAGMA Q/V layout for the hybrid 30B pack.
#pragma once
#include <cuda_runtime_api.h>

namespace basalt::models::museglimmer::lora {
constexpr int E = 6656, Q = 4096, V = 256, R = 8, stride = 2 * (Q + V);
constexpr int first = 32, count = 4, step = 2, floats = (2 * E + Q + V) * R;

// scratch holds rows * 2R floats. The caller reuses the dead pre-RoPE Q buffer.
void apply(const float* weights, const float* x, const float* norm, float eps,
           float* scratch, float* qgkv, int rows, cudaStream_t stream);
}  // namespace basalt::models::museglimmer::lora
