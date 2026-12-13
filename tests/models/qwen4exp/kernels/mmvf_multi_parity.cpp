// tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp - the multi-token BF16 MMVF launches (one weight, and two weights as a
// pair) against one single-row bf16_gemv_fp32_mmvf call per output row and token, bitwise, over the window widths a batch
// window reaches; the widest windows' time per launch is printed.
//   mmvf_multi_parity [iters]
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
uint16_t f2bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}
// The solo PLE projects 2048 floats into 8192 key and 2048 value components. Rotate the activations
// so the same token visits each position, including the change of kernel after four tokens.
int ple_pair() {
    constexpr int n = 2048, key = 8192, value = 2048, rows = key + value;
    std::mt19937 rng(198);
    std::normal_distribution<float> normal(0.f, 0.05f);
    std::vector<float> x(8 * n);
    std::vector<uint16_t> w(rows * n);
    for (auto& a : x) a = normal(rng);
    for (auto& a : w) a = f2bf16(normal(rng));
    auto* dx = dalloc<float>(x.size());
    auto* dw = dalloc<uint16_t>(w.size());
    auto* dy = dalloc<float>(8 * rows);
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "PLE weights");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "PLE activations");
    for (int t = 0; t < 8; ++t)
        k::bf16_gemv_fp32_mmvf(dx + t * n, dw, dy + t * rows, n, rows, nullptr);
    const auto ref = down(dy, 8 * rows);
    int bad = 0;
    double max_abs = 0, max_rel = 0, peak = 0;
    for (int r = 0; r < rows; ++r) {
        double sums[8]{};
        for (int i = 0; i < n; ++i) {
            const uint32_t bits = uint32_t(w[r * n + i]) << 16;
            float v;
            std::memcpy(&v, &bits, 4);
            for (int t = 0; t < 8; ++t) sums[t] += double(v) * x[t * n + i];
        }
        for (int t = 0; t < 8; ++t) {
            const double err = std::abs(ref[t * rows + r] - sums[t]);
            max_abs = std::max(max_abs, err);
            if (sums[t] != 0) max_rel = std::max(max_rel, err / std::abs(sums[t]));
            peak = std::max(peak, std::abs(sums[t]));
        }
    }
    std::printf("PLE vs double: max abs %.6g relative %.6g\n", max_abs, max_rel);
    if (!(max_abs <= 1e-5 * peak)) ++bad;
    for (int width = 1; width <= 8; ++width) {
        if (width > 1) std::rotate(x.begin(), x.end() - n, x.end());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "rotate PLE");
        ck(cudaMemset(dy, 0xff, 8 * rows * 4), "clear PLE");
        k::bf16_gemv_fp32_mmvf_pair(dx, n, dw, dy, key, key, dw + key * n, dy + width * key, value, value,
                                    n, width, nullptr);
        const auto got = down(dy, width * rows);
        for (int t = 0; t < width; ++t) {
            const float* expected = ref.data() + ((t + 9 - width) % 8) * rows;
            if (std::memcmp(expected, got.data() + t * key, key * 4) ||
                std::memcmp(expected + key, got.data() + width * key + t * value, value * 4)) {
                std::fprintf(stderr, "PLE pair mismatch at width %d row %d\n", width, t);
                ++bad;
            }
        }
    }
    cudaFree(dy); cudaFree(dw); cudaFree(dx);
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_tok = 256;
    int bad = ple_pair();
    for (const int n_in : {2048, 4096, 512}) {
        for (const int n_out : {32, 128, 257, 512, 2048}) {
            std::vector<uint16_t> w((size_t) n_out * n_in);
            for (auto& v : w) v = f2bf16(nd(rng) * 0.05f);
            std::vector<float> x((size_t) max_tok * n_in);
            for (auto& v : x) v = nd(rng);
            uint16_t* dw = dalloc<uint16_t>(w.size());
            float* dx = dalloc<float>(x.size());
            float *dy = dalloc<float>((size_t) max_tok * n_out), *dref = dalloc<float>((size_t) max_tok * n_out);
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < max_tok; ++t) k::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw, dref + (size_t) t * n_out, n_in, n_out, nullptr);
            const std::vector<float> ref = down(dref, (size_t) max_tok * n_out);
            for (const int n_tok : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 64, 100, 240, 256}) {
                ck(cudaMemset(dy, 0, (size_t) max_tok * n_out * 4), "clr");
                k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                std::vector<float> got = down(dy, (size_t) max_tok * n_out);
                std::vector<float> want(ref.begin(), ref.begin() + (size_t) n_tok * n_out);
                got.resize(want.size());
                const size_t d = ndiff(got, want);
                if (d) { std::printf("multi n_in %d n_out %d n_tok %d: %zu outputs differ\n", n_in, n_out, n_tok, d); ++bad; }
                if (n_out >= 2) {   // the same weight as two halves of a pair (plus 256+1 and unaligned 127+130 on 257)
                    std::vector<int> splits = {n_out / 2};
                    if (n_out == 257) { splits.push_back(256); splits.push_back(127); }
                    for (const int n0 : splits) {
                        const int n1 = n_out - n0;
                        float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                        k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                        const std::vector<float> g0 = down(y0, (size_t) n_tok * n0), g1 = down(y1, (size_t) n_tok * n1);
                        size_t dp = 0;
                        for (int t = 0; t < n_tok; ++t) {
                            dp += std::memcmp(&g0[(size_t) t * n0], &ref[(size_t) t * n_out], (size_t) n0 * 4) != 0;
                            dp += std::memcmp(&g1[(size_t) t * n1], &ref[(size_t) t * n_out + n0], (size_t) n1 * 4) != 0;
                        }
                        if (dp) { std::printf("pair n_in %d n0 %d n1 %d n_tok %d: %zu rows differ\n", n_in, n0, n1, n_tok, dp); ++bad; }
                        cudaFree(y0); cudaFree(y1);
                    }
                }
            }
            if (n_in == 2048 && (n_out == 128 || n_out == 257 || n_out == 512)) {
                cudaEvent_t a, b;
                cudaEventCreate(&a); cudaEventCreate(&b);
                for (const int n_tok : {64, 110, 240}) {
                    cudaEventRecord(a);
                    for (int i = 0; i < iters; ++i) k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                    cudaEventRecord(b);
                    cudaEventSynchronize(b);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, a, b);
                    std::printf("multi n_in %d n_out %d n_tok %d: %.1f us\n", n_in, n_out, n_tok, 1000.0 * ms / iters);
                    if (n_out == 257) {
                        const int n0 = 256, n1 = 1;
                        float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                        cudaEventRecord(a);
                        for (int i = 0; i < iters; ++i)
                            k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                        cudaEventRecord(b);
                        cudaEventSynchronize(b);
                        cudaEventElapsedTime(&ms, a, b);
                        std::printf("pair  n_in %d n0 256 n1 1 n_tok %d: %.1f us\n", n_in, n_tok, 1000.0 * ms / iters);
                        cudaFree(y0); cudaFree(y1);
                    }
                }
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dref);
        }
    }
    std::printf(bad ? "FAILED\n" : "PASSED\n");
    return bad ? 1 : 0;
}
