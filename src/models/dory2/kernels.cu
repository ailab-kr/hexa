// src/models/dory2/kernels.cu - the steps of a Dory 2 layer between its matrix products (kernels.hpp).
#include "basalt/models/dory2/kernels.hpp"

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
        basalt::log::error("basalt dory2", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ void begin() {
    pdl_launch_dependents();
    pdl_wait();
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ uint16_t bf(float x) {
    const __nv_bfloat16 b = __float2bfloat16(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

constexpr int kThreads = 256;

__global__ void embed_kernel(const uint16_t* __restrict__ embd, const int32_t* __restrict__ tok, float* __restrict__ x) {
    begin();
    const int t = blockIdx.x;
    const uint16_t* row = embd + (int64_t) tok[t] * kEmbd;
    for (int c = threadIdx.x; c < kEmbd; c += blockDim.x) x[(int64_t) t * kEmbd + c] = __uint_as_float((uint32_t) row[c] << 16);
}

__global__ void norm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ g,
                            const float* __restrict__ b, float* __restrict__ xn, uint16_t* __restrict__ act) {
    constexpr int kPer = kEmbd / kThreads;
    __shared__ float part[kThreads / 32];
    begin();
    const int64_t r = (int64_t) blockIdx.x * kEmbd;
    const int tid = threadIdx.x;
    float v[kPer], s = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        v[i] = x[r + i * kThreads + tid];
        s += v[i] * v[i];
    }
    s = warp_sum(s);
    if ((tid & 31) == 0) part[tid >> 5] = s;
    __syncthreads();
    s = 0.0f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) s += part[i];
    const float k = 1.0f / sqrtf(s / kEmbd + kEps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = i * kThreads + tid;
        float y = v[i] * k * w[c];
        if (g) y = y * g[c] + b[c];
        if (xn) xn[r + c] = y;
        if (act) act[r + c] = bf(y);
    }
}

__global__ void add_pack_kernel(const float* __restrict__ x, const float* __restrict__ y, uint16_t* __restrict__ act) {
    begin();
    for (int c = threadIdx.x; c < kEmbd; c += blockDim.x) {
        const int64_t i = (int64_t) blockIdx.x * kEmbd + c;
        act[i] = bf(x[i] + y[i]);
    }
}

__global__ void add_gated_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ gate) {
    begin();
    for (int c = threadIdx.x; c < kEmbd; c += blockDim.x) x[(int64_t) blockIdx.x * kEmbd + c] += y[(int64_t) blockIdx.x * kEmbd + c] * gate[c];
}

__global__ void relu2_kernel(const float* __restrict__ y, uint16_t* __restrict__ act) {
    constexpr int kPart = kFf / 4;
    begin();
    for (int c = threadIdx.x + blockIdx.y * kPart; c < (int) (blockIdx.y + 1) * kPart; c += blockDim.x) {
        const int64_t i = (int64_t) blockIdx.x * kFf + c;
        const float v = y[i] > 0.0f ? y[i] : 0.0f;
        act[i] = bf(v * v);
    }
}

// One key head and its twelve value heads: thread (w, i) holds column i of value head w's state [64 keys][32 values], so
// S^T k is a sum within the thread. The rows run in order from the state after *pos tokens.
__global__ void delta_kernel(DeltaArgs a, int T, bool keep) {
    __shared__ float key[4][kKeyDim];
    __shared__ float part[12];
    begin();
    const int pos = a.pos[0];
    const int kh = blockIdx.x, tid = threadIdx.x, w = tid >> 5, i = tid & 31, h = kh * 12 + w;
    const auto slot = [&](int p) { return a.state + (int64_t) (p & (kStates - 1)) * kStateFloats + (int64_t) h * kKeyDim * kValueDim; };
    const float* s0 = slot(pos);
    float S[kKeyDim];
#pragma unroll
    for (int s = 0; s < kKeyDim; ++s) S[s] = s0[s * kValueDim + i];
    const auto conv = [&](int c, int t) {
        float r = 0.0f;
#pragma unroll
        for (int tap = 0; tap < kConvTaps; ++tap) {
            const int q = t - (kConvTaps - 1) + tap;
            const float x = q < 0 ? a.ring[(int64_t) ((pos + q) & (kRing - 1)) * kConvChannels + c] : a.raw[(int64_t) q * kConvChannels + c];
            r += a.conv[c * kConvTaps + tap] * x;
            if (tap == kConvTaps - 1) a.ring[(int64_t) ((pos + t) & (kRing - 1)) * kConvChannels + c] = x;
        }
        return silu(r);
    };
    constexpr int kK0 = 3 * kEmbd, kQ0 = kK0 + 3 * kKeyHeads * kKeyDim;   // where k and q start among the channels
    for (int t = 0; t < T; ++t) {
        float v[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) v[j] = conv(j * kEmbd + h * kValueDim + i, t);
        float kv = 0.0f;
        const int vec = tid >> 6, e = tid & 63;   // the three keys and the query, unit length
        if (tid < 4 * kKeyDim) {
            kv = conv(vec < 3 ? kK0 + vec * kKeyHeads * kKeyDim + kh * kKeyDim + e : kQ0 + kh * kKeyDim + e, t);
            const float s = warp_sum(kv * kv);
            if (i == 0) part[w] = s;
        }
        __syncthreads();
        if (tid < 4 * kKeyDim) key[vec][e] = kv / sqrtf(part[vec * 2] + part[vec * 2 + 1] + 1e-6f);
        __syncthreads();
        const float* coef = a.coef + (int64_t) t * kCoefs;
        const float dec = expf(softplus(coef[h] + a.dt[h]) * a.a[h]);
#pragma unroll
        for (int s = 0; s < kKeyDim; ++s) S[s] *= dec;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float d = 0.0f;
#pragma unroll
            for (int s = 0; s < kKeyDim; ++s) d = fmaf(S[s], key[j][s], d);
            d = (v[j] - d) * sigmoid(coef[kValueHeads + j * kValueHeads + h]);
#pragma unroll
            for (int s = 0; s < kKeyDim; ++s) S[s] = fmaf(key[j][s], d, S[s]);
        }
        float o = 0.0f;
#pragma unroll
        for (int s = 0; s < kKeyDim; ++s) o = fmaf(S[s], key[3][s], o);
        const int c = h * kValueDim + i;
        o = o * 0.125f * silu(a.gate[(int64_t) t * kEmbd + c]);
        const float q = warp_sum(o * o);
        __syncthreads();
        if (i == 0) part[w] = q;
        __syncthreads();
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 12; ++j) m += part[j];
        a.act[(int64_t) t * kEmbd + c] = bf(o / sqrtf(m / (12 * kValueDim) + kEps) * a.gamma[c]);
        if (keep || t == T - 1) {
            float* s1 = slot(pos + 1 + t);
#pragma unroll
            for (int s = 0; s < kKeyDim; ++s) s1[s * kValueDim + i] = S[s];
        }
        __syncthreads();
    }
}

__global__ void kv_kernel(const float* __restrict__ k, const float* __restrict__ v, const int32_t* __restrict__ pos,
                          __half* __restrict__ kc, __half* __restrict__ vc) {
    begin();
    constexpr int n = kKvHeads * kHeadDim;
    const int64_t cell = pos[0] + (int) blockIdx.x;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        kc[cell * n + c] = __float2half(k[(int64_t) blockIdx.x * n + c]);
        vc[cell * n + c] = __float2half(v[(int64_t) blockIdx.x * n + c]);
    }
}

// The int8 cache as the attention reads it: per 64 values a scale of amax / 127 (stored fp16), codes rounded to nearest
// against the stored scale. Block (row, 0: k, 1: v); a group of 64 is two warps.
__global__ void kv8_kernel(const float* __restrict__ k, const float* __restrict__ v, const int32_t* __restrict__ pos, kernels::KvInt8 q8) {
    __shared__ float part[kThreads / 32];
    begin();
    constexpr int n = kKvHeads * kHeadDim;
    const int64_t cell = pos[0] + (int) blockIdx.x;
    const float* x = (blockIdx.y ? v : k) + (int64_t) blockIdx.x * n;
    int8_t* codes = (blockIdx.y ? q8.v : q8.k) + cell * n;
    uint16_t* scales = (blockIdx.y ? q8.vs : q8.ks) + cell * (n / 64);
    const int tid = threadIdx.x, w = tid >> 5;
    for (int c = tid; c < n; c += kThreads) {
        float a = fabsf(x[c]);
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        if ((tid & 31) == 0) part[w] = a;
        __syncthreads();
        a = fmaxf(part[w & ~1], part[w | 1]);
        const __half h = __float2half_rn(a / 127.0f);
        const float s = __half2float(h);
        codes[c] = (int8_t) fmaxf(-127.0f, fminf(127.0f, s > 0.0f ? rintf(x[c] / s) : 0.0f));
        if ((tid & 63) == 0) scales[c / 64] = __half_as_ushort(h);
        __syncthreads();
    }
}

__global__ void loop_in_kernel(const float* __restrict__ s, const float* __restrict__ h, float* __restrict__ li,
                               uint16_t* __restrict__ act, float* __restrict__ x) {
    begin();
    for (int c = threadIdx.x; c < kEmbd; c += blockDim.x) {
        const int64_t i = (int64_t) blockIdx.x * kEmbd + c;
        const float v = s[i] + h[i];
        li[i] = v;
        act[i] = bf(v);
        if (x) x[i] = v;
    }
}

__global__ void mix_kernel(float* __restrict__ x, const float* __restrict__ h, const float* __restrict__ mix) {
    begin();
    for (int c = threadIdx.x; c < kEmbd; c += blockDim.x) x[(int64_t) blockIdx.x * kEmbd + c] += h[(int64_t) blockIdx.x * kEmbd + c] * mix[c];
}

__global__ void loop_out_kernel(float* __restrict__ s, const float* __restrict__ x, const float* __restrict__ p,
                                const float* __restrict__ pb, const float* __restrict__ alpha, const float* __restrict__ ex) {
    begin();
    for (int c = threadIdx.x; c < kEmbd; c += blockDim.x) {
        const int64_t i = (int64_t) blockIdx.x * kEmbd + c;
        s[i] += sigmoid(p[i] + pb[c]) * alpha[c] * ex[c] * (x[i] - s[i]);
    }
}

const dim3 kBlock(kThreads);

}  // namespace

void embed(const uint16_t* embd, const int32_t* tok, float* x, int T, cudaStream_t st) {
    launch_pdl(embed_kernel, dim3(T), kBlock, 0, st, embd, tok, x);
    check("embed");
}
void norm(const float* x, const float* w, const float* g, const float* b, float* xn, uint16_t* act, int T, cudaStream_t st) {
    launch_pdl(norm_kernel, dim3(T), kBlock, 0, st, x, w, g, b, xn, act);
    check("norm");
}
void add_pack(const float* x, const float* y, uint16_t* act, int T, cudaStream_t st) {
    launch_pdl(add_pack_kernel, dim3(T), kBlock, 0, st, x, y, act);
    check("add_pack");
}
void add_gated(float* x, const float* y, const float* gate, int T, cudaStream_t st) {
    launch_pdl(add_gated_kernel, dim3(T), kBlock, 0, st, x, y, gate);
    check("gated add");
}
void relu2_pack(const float* y, uint16_t* act, int T, cudaStream_t st) {
    launch_pdl(relu2_kernel, dim3(T, 4), kBlock, 0, st, y, act);
    check("relu2");
}
void delta(const DeltaArgs& a, int T, bool keep, cudaStream_t st) {
    launch_pdl(delta_kernel, dim3(kKeyHeads), dim3(12 * kValueDim), 0, st, a, T, keep);
    check("delta product");
}
void kv_store(const float* k, const float* v, const int32_t* pos, uint16_t* kc, uint16_t* vc, const kernels::KvInt8& q8, int T, cudaStream_t st) {
    if (q8.k) launch_pdl(kv8_kernel, dim3(T, 2), kBlock, 0, st, k, v, pos, q8);
    else launch_pdl(kv_kernel, dim3(T), kBlock, 0, st, k, v, pos, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc));
    check("kv store");
}
void loop_in(const float* s, const float* h, float* li, uint16_t* act, float* x, int T, cudaStream_t st) {
    launch_pdl(loop_in_kernel, dim3(T), kBlock, 0, st, s, h, li, act, x);
    check("loop entry");
}
void mix_in(float* x, const float* h, const float* mix, int T, cudaStream_t st) {
    launch_pdl(mix_kernel, dim3(T), kBlock, 0, st, x, h, mix);
    check("loop mix");
}
void loop_out(float* s, const float* x, const float* p, const float* pb, const float* alpha, const float* exit, int T, cudaStream_t st) {
    launch_pdl(loop_out_kernel, dim3(T), kBlock, 0, st, s, x, p, pb, alpha, exit);
    check("loop end");
}

}  // namespace basalt::models::dory2
