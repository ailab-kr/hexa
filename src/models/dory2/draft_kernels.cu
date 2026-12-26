// src/models/dory2/draft_kernels.cu - the block drafter's steps between its matrix products (draft_kernels.hpp).
#include "basalt/models/dory2/draft_kernels.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::models::dory2 {
namespace {

using kernels::launch_pdl;
using kernels::pdl_launch_dependents;
using kernels::pdl_wait;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt dory2", "draft %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
__device__ __forceinline__ void begin() {
    pdl_launch_dependents();
    pdl_wait();
}
__device__ __forceinline__ uint16_t bf(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float unbf(uint16_t x) { return __uint_as_float((uint32_t) x << 16); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

constexpr int kThreads = 256, kWarps = kThreads / 32, kHalf = kDraftHead / 2;
static_assert(kHalf == 32, "a lane holds one rotary pair");

// A head's row: RMS norm times w, then the rotation of position p. Lane i holds pair i.
struct Pair { float a, b; };
__device__ __forceinline__ Pair turned(const float* x, const float* w, float eps, int p, int lane) {
    Pair v = {x[2 * lane], x[2 * lane + 1]};
    const float k = 1.0f / sqrtf(warp_sum(v.a * v.a + v.b * v.b) / kDraftHead + eps);
    v.a *= k * w[2 * lane], v.b *= k * w[2 * lane + 1];
    const float t = (float) p * powf(10000.0f, -(float) lane / kHalf), c = cosf(t), s = sinf(t);
    return {v.a * c - v.b * s, v.a * s + v.b * c};
}

__global__ void rows_kernel(const uint16_t* __restrict__ from, const int32_t* __restrict__ pos, uint16_t* __restrict__ to, bool store) {
    begin();
    const int64_t t = blockIdx.x, cell = (pos[0] + (int) t) % kDraftCells;
    const uint16_t* a = from + (store ? t : cell) * kEmbd;
    uint16_t* b = to + (store ? cell : t) * kEmbd;
    for (int c = threadIdx.x; c < kEmbd; c += blockDim.x) b[c] = a[c];
}

__global__ void embed_kernel(const uint16_t* __restrict__ embd, const int32_t* __restrict__ tok, float scale, uint16_t* __restrict__ act) {
    begin();
    const uint16_t* row = embd + (int64_t) tok[blockIdx.x] * kEmbd;
    for (int c = threadIdx.x; c < kEmbd; c += blockDim.x) act[(int64_t) blockIdx.x * kEmbd + c] = bf(unbf(row[c]) * scale);
}

// Block (row, head): one warp for the key, one for the value.
__global__ void store_kernel(const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ w, float eps,
                             const int32_t* __restrict__ pos, uint16_t* __restrict__ kc, uint16_t* __restrict__ vc) {
    begin();
    const int lane = threadIdx.x & 31, p = pos[0] + (int) blockIdx.x;
    const int64_t src = (int64_t) blockIdx.x * kDraftWidth + (int) blockIdx.y * kDraftHead;
    const int64_t dst = (int64_t) (p % kDraftCells) * kDraftWidth + (int) blockIdx.y * kDraftHead;
    if (threadIdx.x < 32) {
        const Pair r = turned(k + src, w, eps, p, lane);
        kc[dst + 2 * lane] = __half_as_ushort(__float2half_rn(r.a)), kc[dst + 2 * lane + 1] = __half_as_ushort(__float2half_rn(r.b));
    } else {
        vc[dst + 2 * lane] = __half_as_ushort(__float2half_rn(v[src + 2 * lane]));
        vc[dst + 2 * lane + 1] = __half_as_ushort(__float2half_rn(v[src + 2 * lane + 1]));
    }
}

// Block (row, head): warp w sums cells w, w + 8, ... with a running softmax maximum; the warps' sums meet in shared memory.
__global__ void attn_kernel(const float* __restrict__ q, const float* __restrict__ w, float eps, const int32_t* __restrict__ pos,
                            const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc, int T, uint16_t* __restrict__ out) {
    __shared__ float top[kWarps], sum[kWarps], part[kWarps][kDraftHead];
    begin();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = blockIdx.x, head = blockIdx.y;
    const int p0 = pos[0], from = pos[1];   // the block's first position, the context's first row
    const int64_t at = (int64_t) row * kDraftWidth + head * kDraftHead;
    const Pair r = turned(q + at, w, eps, p0 + row, lane);
    float m = -1e30f, s = 0.0f, x = 0.0f, y = 0.0f;
    for (int p = from + warp; p < p0 + T; p += kWarps) {
        const int64_t c = (int64_t) (p % kDraftCells) * kDraftWidth + head * kDraftHead + 2 * lane;
        const __half2 k = *reinterpret_cast<const __half2*>(kc + c), v = *reinterpret_cast<const __half2*>(vc + c);
        const float2 kf = __half22float2(k), vf = __half22float2(v);
        const float d = warp_sum(r.a * kf.x + r.b * kf.y) * 0.125f;   // 1 / sqrt(64)
        if (d > m) {
            const float e = expf(m - d);
            s *= e, x *= e, y *= e, m = d;
        }
        const float e = expf(d - m);
        s += e, x += e * vf.x, y += e * vf.y;
    }
    if (lane == 0) top[warp] = m, sum[warp] = s;
    part[warp][2 * lane] = x, part[warp][2 * lane + 1] = y;
    __syncthreads();
    if (threadIdx.x >= kDraftHead) return;
    float best = top[0];
    for (int i = 1; i < kWarps; ++i) best = fmaxf(best, top[i]);
    float a = 0.0f, b = 0.0f;
    for (int i = 0; i < kWarps; ++i) {
        const float e = expf(top[i] - best);
        a += e * part[i][threadIdx.x], b += e * sum[i];
    }
    out[at + threadIdx.x] = bf(a / b);
}

__global__ void scatter_kernel(const float* __restrict__ y, const int32_t* __restrict__ slot, float* __restrict__ logits) {
    begin();
    constexpr int kPart = 512;
    const int a = blockIdx.x * kPart;
    for (int c = threadIdx.x; c < kPart; c += blockDim.x) {
        const int s = slot[a + c];
        logits[a + c] = s < 0 ? -1e30f : y[s];
    }
}

// One block: the pick's share of the softmax over the drafter's own words.
__global__ void chance_kernel(const float* __restrict__ y, const int32_t* __restrict__ slot, const int32_t* __restrict__ tok, int n, float* __restrict__ out) {
    __shared__ float part[kWarps];
    begin();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, s = slot[tok[0]];
    if (s < 0) {
        if (threadIdx.x == 0) out[0] = 0.0f;
        return;
    }
    const float at = y[s];   // the sum of exp(y - the pick's) is the chance's inverse
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads) sum += expf(fminf(y[i] - at, 40.0f));
    sum = warp_sum(sum);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < kWarps; ++i) sum += part[i];
    out[0] = 1.0f / sum;
}

}  // namespace

void draft_rows_store(const uint16_t* act, const int32_t* pos, uint16_t* ring, int T, cudaStream_t st) {
    launch_pdl(rows_kernel, dim3(T), dim3(kThreads), 0, st, act, pos, ring, true);
    check("rows");
}
void draft_rows_load(const uint16_t* ring, const int32_t* pos, uint16_t* act, int T, cudaStream_t st) {
    launch_pdl(rows_kernel, dim3(T), dim3(kThreads), 0, st, ring, pos, act, false);
    check("rows");
}
void draft_embed(const uint16_t* embd, const int32_t* tok, float scale, uint16_t* act, int T, cudaStream_t st) {
    launch_pdl(embed_kernel, dim3(T), dim3(kThreads), 0, st, embd, tok, scale, act);
    check("embedding");
}
void draft_store(const float* k, const float* v, const float* w, float eps, const int32_t* pos, uint16_t* kc, uint16_t* vc, int T, cudaStream_t st) {
    launch_pdl(store_kernel, dim3(T, kDraftWidth / kDraftHead), dim3(64), 0, st, k, v, w, eps, pos, kc, vc);
    check("keys");
}
void draft_attend(const float* q, const float* w, float eps, const int32_t* pos, const uint16_t* kc, const uint16_t* vc, uint16_t* act, int T, cudaStream_t st) {
    launch_pdl(attn_kernel, dim3(T, kDraftWidth / kDraftHead), dim3(kThreads), 0, st, q, w, eps, pos, kc, vc, T, act);
    check("attention");
}
void draft_scatter(const float* y, const int32_t* slot, float* logits, cudaStream_t st) {
    launch_pdl(scatter_kernel, dim3(kVocab / 512), dim3(kThreads), 0, st, y, slot, logits);
    check("logits");
}
void draft_chance(const float* y, const int32_t* slot, const int32_t* tok, int n, float* out, cudaStream_t st) {
    launch_pdl(chance_kernel, dim3(1), dim3(kThreads), 0, st, y, slot, tok, n, out);
    check("chance");
}

}  // namespace basalt::models::dory2
