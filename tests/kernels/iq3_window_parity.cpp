// tests/kernels/iq3_window_parity.cpp - iq3_window (an IQ3_S or IQ3_XXS matrix against up to 16 q8_1 columns on the
// int8 tensor cores) against iq_mmvq, which it must equal bitwise, and against a double reference built from the GPU's
// own dequantizer (validated against gguf-py by iq_parity) and the dequantized q8_1 activations.  Synthetic blocks, no
// model; the shapes are a 6656-wide model's MLP (19968 x 6656 and 6656 x 19968) and partial row blocks.
//
//     build/iq3_window_parity            the checks (a ctest; needs the GPU)
//     build/iq3_window_parity --bench    the checks, then timings of both kernels at 16 columns and of iq3_window at fewer
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) { return t == 18 ? "IQ3_XXS" : "IQ3_S"; }

// `rows` rows of `n` values: random bytes (every grid index is in range), then a finite fp16 scale in each block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, 256);
    std::vector<uint8_t> w((size_t) rows * rb);
    for (size_t i = 0; i < w.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(&w[i], &v, std::min<size_t>(4, w.size() - i));
    }
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = (uint16_t) ((rng() % 4 == 0 ? 0x8000 : 0) | ((2 + rng() % 7) << 10) | (rng() % 1024));   // 2^-13 .. 2^-6
        std::memcpy(&w[o], &h, 2);
    }
    return w;
}

struct Case {
    uint8_t *dw = nullptr, *dxq = nullptr;
    float *dy = nullptr, *dy_ref = nullptr;
    std::vector<float> wf;
    std::vector<double> xd;
    size_t w_bytes = 0;
};

Case make(int t, int n_in, int n_out, int cols, cudaStream_t s, std::mt19937& rng, bool reference) {
    Case c;
    const auto w = random_rows(t, n_out, n_in, rng);
    c.w_bytes = w.size();
    c.dw = dalloc<uint8_t>(w.size());
    ck(cudaMemcpy(c.dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) cols * n_in);
    for (auto& v : x) v = nd(rng);
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    const size_t xq_bytes = (size_t) cols * (n_in / 32) * 36;
    c.dxq = dalloc<uint8_t>(xq_bytes);
    k::quantize_q8_1_rows(dx, cols, n_in, c.dxq, s);
    c.dy = dalloc<float>((size_t) cols * n_out);
    c.dy_ref = dalloc<float>((size_t) cols * n_out);
    if (reference) {
        float* dwf = dalloc<float>((size_t) n_out * n_in);
        k::iq_dequant_f32(t, c.dw, (int64_t) n_out * n_in, dwf, s);
        c.wf.resize((size_t) n_out * n_in);
        ck(cudaMemcpy(c.wf.data(), dwf, c.wf.size() * 4, cudaMemcpyDeviceToHost), "wf");
        std::vector<uint8_t> xq(xq_bytes);
        ck(cudaMemcpy(xq.data(), c.dxq, xq_bytes, cudaMemcpyDeviceToHost), "xq");
        c.xd.resize((size_t) cols * n_in);
        for (size_t b = 0; b < c.xd.size() / 32; ++b) {
            uint16_t dh;
            std::memcpy(&dh, &xq[b * 36], 2);
            const double d = k::f32_from_f16(dh);
            for (int i = 0; i < 32; ++i) c.xd[b * 32 + i] = d * (int8_t) xq[b * 36 + 4 + i];
        }
        cudaFree(dwf);
    }
    ck(cudaStreamSynchronize(s), "sync");
    cudaFree(dx);
    return c;
}

void release(Case& c) { cudaFree(c.dw), cudaFree(c.dxq), cudaFree(c.dy), cudaFree(c.dy_ref); }

// Every column count 1..16: bitwise against iq_mmvq, the rows past n_out untouched; `ref_rows` rows of every column
// against the double reference (max absolute error, and the error over the sum of the magnitudes)
void check(int t, int n_in, int n_out, int ref_rows, cudaStream_t s, std::mt19937& rng) {
    const int max_cols = 16;
    Case c = make(t, n_in, n_out, max_cols, s, rng, true);
    std::vector<float> y((size_t) max_cols * n_out), y_ref(y.size());
    int bad = 0;
    double worst_abs = 0, worst_rel = 0;
    for (int nc = 1; nc <= max_cols; ++nc) {
        ck(cudaMemset(c.dy, 0xFF, y.size() * 4), "memset");
        ck(cudaMemset(c.dy_ref, 0xFF, y.size() * 4), "memset");
        k::iq_mmvq(t, c.dw, c.dxq, c.dy_ref, n_in, n_out, nc, s);
        k::iq3_window(t, c.dw, c.dxq, c.dy, n_in, n_out, nc, s);
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(y.data(), c.dy, y.size() * 4, cudaMemcpyDeviceToHost), "y");
        ck(cudaMemcpy(y_ref.data(), c.dy_ref, y.size() * 4, cudaMemcpyDeviceToHost), "y_ref");
        const size_t diff = std::memcmp(y.data(), y_ref.data(), y.size() * 4) == 0 ? 0 : [&] {
            size_t n = 0;
            for (size_t i = 0; i < y.size(); ++i) n += std::memcmp(&y[i], &y_ref[i], 4) != 0;
            return n;
        }();
        double num = 0, den = 0, mx = 0;
        bool finite = true;
        for (int col = 0; col < nc; ++col)
            for (int r = 0; r < std::min(ref_rows, n_out); ++r) {
                const int row = (int) ((int64_t) r * (n_out - 1) / std::max(1, std::min(ref_rows, n_out) - 1));
                double acc = 0;
                for (int i = 0; i < n_in; ++i) acc += (double) c.wf[(size_t) row * n_in + i] * c.xd[(size_t) col * n_in + i];
                const float g = y[(size_t) col * n_out + row];
                finite = finite && std::isfinite(g);
                num += std::fabs(g - acc), den += std::fabs(acc), mx = std::max(mx, std::fabs(g - acc));
            }
        const double rel = num / (den + 1e-30);
        worst_abs = std::max(worst_abs, mx), worst_rel = std::max(worst_rel, rel);
        if (diff != 0 || !finite || !(rel < 1e-2)) {
            std::printf("  %-8s %5d x %5d  ncols %2d: %zu outputs differ from iq_mmvq, ref rel %.2e%s  FAIL\n", name_of(t), n_out, n_in, nc,
                        diff, rel, finite ? "" : ", non-finite");
            ++bad;
        }
    }
    std::printf("%-8s %5d x %5d  iq3_window ncols 1..16: %s; double reference max abs %.3e, rel %.2e\n", name_of(t), n_out, n_in,
                bad ? "FAIL" : "bitwise equal to iq_mmvq", worst_abs, worst_rel);
    g_fail += bad;
    release(c);
}

void bench(int t, int n_in, int n_out, cudaStream_t s, std::mt19937& rng) {
    Case c = make(t, n_in, n_out, 16, s, rng, false);
    auto time = [&](auto&& f) {
        for (int i = 0; i < 20; ++i) f();
        ck(cudaStreamSynchronize(s), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        const int n = 200;
        for (int i = 0; i < n; ++i) f();
        ck(cudaStreamSynchronize(s), "sync");
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
    };
    const double a = time([&] { k::iq_mmvq(t, c.dw, c.dxq, c.dy_ref, n_in, n_out, 16, s); });
    const double b = time([&] { k::iq3_window(t, c.dw, c.dxq, c.dy, n_in, n_out, 16, s); });
    const double gb = (double) c.w_bytes / 1e9;
    std::printf("%-8s %5d x %5d  16 columns: iq_mmvq %.1f us (%.0f GB/s of the matrix), iq3_window %.1f us (%.0f GB/s)\n", name_of(t),
                n_out, n_in, a, 2 * gb / (a * 1e-6), b, gb / (b * 1e-6));
    for (int nc : {1, 2, 4, 8, 9, 12})
        std::printf("    %2d columns: iq3_window %.1f us\n", nc, time([&] { k::iq3_window(t, c.dw, c.dxq, c.dy, n_in, n_out, nc, s); }));
    release(c);
}

}  // namespace

int main(int argc, char** argv) {
    const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    if (!k::iq3_window_supported(21, 512)) {
        std::printf("iq3_window_parity: no int8 tensor cores on this device or build: skipped\n");
        return 0;
    }
    std::mt19937 rng(21);
    for (int t : {18, 21}) {
        check(t, 6656, 19968, 96, s, rng);   // gate and up
        check(t, 19968, 6656, 96, s, rng);   // down
        check(t, 512, 67, 67, s, rng);       // a partial block of rows
        check(t, 2560, 5, 5, s, rng);
        check(t, 1024, 33, 33, s, rng);
    }
    if (do_bench)
        for (int t : {18, 21}) bench(t, 6656, 19968, s, rng), bench(t, 19968, 6656, s, rng);
    std::printf("iq3_window_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
