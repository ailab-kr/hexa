// Add (alpha/rank) * B A RMSNorm(x) to the Q and V planes before attention preparation.
#include "../lora.hpp"
#include <cuda_runtime.h>

namespace basalt::models::museglimmer::lora {
namespace {
__global__ void project(const float* x, const float* norm, const float* weights, float* u, float eps) {
    const int t = threadIdx.x, row = blockIdx.y, j = blockIdx.x;
    const float* a = weights + (j < R ? j * E : (E + Q) * R + (j - R) * E);
    float sum = 0, dot = 0;
    for (int i = t; i < E; i += 256) {
        const float v = x[row * E + i];
        sum += v * v;
        dot += v * norm[i] * a[i];
    }
    __shared__ float squares[256], dots[256];
    squares[t] = sum;
    dots[t] = dot;
    for (int n = 128; n; n >>= 1) {
        __syncthreads();
        if (t < n) {
            squares[t] += squares[t + n];
            dots[t] += dots[t + n];
        }
    }
    if (!t) u[row * 2 * R + j] = dots[0] * rsqrtf(squares[0] / E + eps);
}

__global__ void expand(const float* weights, const float* u, float* y) {
    const int i = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    const float* b = weights + ((i < Q ? E : 2 * E) + i) * R;
    float dot = 0;
    for (int k = 0; k < R; ++k) dot += b[k] * u[row * 2 * R + (i < Q ? 0 : R) + k];
    y[row * stride + (i < Q ? i : i + Q + V)] += 2 * dot;
}
}  // namespace

void apply(const float* weights, const float* x, const float* norm, float eps,
           float* scratch, float* qgkv, int rows, cudaStream_t stream) {
    project<<<dim3(2 * R, rows), 256, 0, stream>>>(x, norm, weights, scratch, eps);
    expand<<<dim3((Q + V) / 256, rows), 256, 0, stream>>>(weights, scratch, qgkv);
}
}  // namespace basalt::models::museglimmer::lora
