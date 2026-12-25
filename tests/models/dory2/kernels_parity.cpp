// tests/models/dory2/kernels_parity.cpp - the Dory 2 kernels on random inputs of the model's geometry: against references in
// double precision, and the same bits for a row at any window width and across a rewind. --bench: time a call. 77: no GPU.
#include "basalt/models/dory2/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace basalt::models::dory2;

namespace {

int g_failures = 0;
void check(bool ok, const char* what, double a = 0, double r = 0) {
    std::printf("%s %s (max abs %.3g, rel %.3g)\n", ok ? "ok  " : "FAIL", what, a, r);
    if (!ok) ++g_failures;
}
template <class T>
T* up(const std::vector<T>& v) {
    void* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("FAIL device memory\n");
        std::exit(1);
    }
    return static_cast<T*>(p);
}
template <class T>
std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    cudaDeviceSynchronize();
    cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}
float wide(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double silu(double x) { return x / (1 + std::exp(-x)); }
double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

// the delta product in double from a zero state: act [T][kEmbd]
std::vector<double> delta_ref(const std::vector<float>& raw, const std::vector<float>& gate, const std::vector<float>& coef, const std::vector<float>& conv,
                              const std::vector<float>& dt, const std::vector<float>& a, const std::vector<float>& gamma, int T) {
    std::vector<double> out((size_t) T * kEmbd);
    std::vector<double> S((size_t) kValueHeads * kKeyDim * kValueDim, 0.0), c((size_t) kConvChannels);
    for (int t = 0; t < T; ++t) {
        for (int ch = 0; ch < kConvChannels; ++ch) {
            double r = 0;
            for (int tap = 0; tap < kConvTaps; ++tap)
                if (const int q = t - 3 + tap; q >= 0) r += (double) conv[(size_t) ch * kConvTaps + tap] * raw[(size_t) q * kConvChannels + ch];
            c[(size_t) ch] = silu(r);
        }
        for (int kh = 0; kh < kKeyHeads; ++kh) {
            double key[4][kKeyDim];
            for (int v = 0; v < 4; ++v) {
                double n = 1e-6;
                for (int e = 0; e < kKeyDim; ++e) key[v][e] = c[(size_t) (3 * kEmbd + v * kKeyHeads * kKeyDim + kh * kKeyDim + e)], n += key[v][e] * key[v][e];
                for (double& x : key[v]) x /= std::sqrt(n);
            }
            double o[12 * kValueDim], ms = 0;
            for (int w = 0; w < 12; ++w) {
                const int h = kh * 12 + w;
                double* s = &S[(size_t) h * kKeyDim * kValueDim];
                const float* cf = &coef[(size_t) t * kCoefs];
                const double dec = std::exp(std::log1p(std::exp((double) cf[h] + dt[(size_t) h])) * a[(size_t) h]);
                for (int e = 0; e < kKeyDim * kValueDim; ++e) s[e] *= dec;
                for (int j = 0; j < 3; ++j)
                    for (int i = 0; i < kValueDim; ++i) {
                        double d = 0;
                        for (int e = 0; e < kKeyDim; ++e) d += s[e * kValueDim + i] * key[j][e];
                        d = (c[(size_t) (j * kEmbd + h * kValueDim + i)] - d) * sigmoid(cf[kValueHeads + j * kValueHeads + h]);
                        for (int e = 0; e < kKeyDim; ++e) s[e * kValueDim + i] += key[j][e] * d;
                    }
                for (int i = 0; i < kValueDim; ++i) {
                    double q = 0;
                    for (int e = 0; e < kKeyDim; ++e) q += s[e * kValueDim + i] * key[3][e];
                    q *= 0.125 * silu(gate[(size_t) t * kEmbd + h * kValueDim + i]);
                    o[w * kValueDim + i] = q, ms += q * q;
                }
            }
            for (int i = 0; i < 12 * kValueDim; ++i) {
                const size_t ch = (size_t) kh * 12 * kValueDim + i;
                out[(size_t) t * kEmbd + ch] = o[i] / std::sqrt(ms / (12 * kValueDim) + kEps) * gamma[ch];
            }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    std::mt19937 rng(7);
    const auto rnd = [&](size_t n, float s, float m = 0) {
        std::normal_distribution<float> d(m, s);
        std::vector<float> v(n);
        for (float& x : v) x = d(rng);
        return v;
    };
    constexpr int T = 24;
    const auto raw = rnd((size_t) T * kConvChannels, 1), gate = rnd((size_t) T * kEmbd, 1), coef = rnd((size_t) T * kCoefs, 1);
    const auto conv = rnd((size_t) kConvChannels * kConvTaps, 0.5f), dt = rnd(kValueHeads, 1, -4), gamma = rnd(kEmbd, 0.3f, 1);
    auto a = rnd(kValueHeads, 0.2f, -1);
    for (float& x : a) x = -std::fabs(x);
    float *d_raw = up(raw), *d_gate = up(gate), *d_coef = up(coef), *d_conv = up(conv), *d_dt = up(dt), *d_a = up(a), *d_gamma = up(gamma);
    float *state = up(std::vector<float>((size_t) kStates * kStateFloats)), *ring = up(std::vector<float>((size_t) kRing * kConvChannels));
    uint16_t* act = up(std::vector<uint16_t>((size_t) T * kEmbd));
    int32_t* pos = up(std::vector<int32_t>(1));
    const auto run = [&](int at, int n, bool keep) {
        const int32_t p = at;
        cudaMemcpy(pos, &p, 4, cudaMemcpyHostToDevice);
        delta({d_raw + (size_t) at * kConvChannels, d_gate + (size_t) at * kEmbd, d_coef + (size_t) at * kCoefs, d_conv, d_dt, d_a, d_gamma, pos, state, ring,
               act + (size_t) at * kEmbd}, n, keep, nullptr);
        cudaDeviceSynchronize();
    };
    const auto clear = [&] {
        cudaMemset(state, 0, (size_t) kStates * kStateFloats * 4);
        cudaMemset(ring, 0, (size_t) kRing * kConvChannels * 4);
    };
    clear();
    run(0, T, false);
    const auto whole = down(act, (size_t) T * kEmbd);
    const auto ref = delta_ref(raw, gate, coef, conv, dt, a, gamma, T);
    double worst = 0, size = 0;
    for (size_t i = 0; i < whole.size(); ++i) worst = std::max(worst, std::fabs(wide(whole[i]) - ref[i])), size = std::max(size, std::fabs(ref[i]));
    check(worst / size < 0.01, "the delta product against double precision, rounded to bf16", worst, worst / size);
    clear();
    int at = 0;
    for (const int n : {1, 7, 3, 2, 5, 6}) run(at, n, true), at += n;
    check(at == T && down(act, (size_t) T * kEmbd) == whole, "the same bits in windows of 1 to 7 rows");
    clear();
    run(0, 10, false), run(10, 7, true), run(12, 7, true), run(19, 5, true);
    check(down(act, (size_t) T * kEmbd) == whole, "the same bits after a window is cut back");

    // the int8 cells: codes nearest against the stored scale, half a step at most from the value
    constexpr int n = kKvHeads * kHeadDim;
    const auto k = rnd((size_t) 5 * n, 2), v = rnd((size_t) 5 * n, 0.1f);
    basalt::kernels::KvInt8 q8;
    q8.k = up(std::vector<int8_t>((size_t) 8 * n)), q8.v = up(std::vector<int8_t>((size_t) 8 * n));
    q8.ks = up(std::vector<uint16_t>((size_t) 8 * n / 64)), q8.vs = up(std::vector<uint16_t>((size_t) 8 * n / 64));
    const int32_t three = 3;
    cudaMemcpy(pos, &three, 4, cudaMemcpyHostToDevice);
    float *d_k = up(k), *d_v = up(v);
    kv_store(d_k, d_v, pos, nullptr, nullptr, q8, 5, nullptr);
    double off = 0;
    for (const auto& [codes, x] : std::vector<std::pair<const int8_t*, const std::vector<float>*>>{{q8.k, &k}, {q8.v, &v}}) {
        const auto c = down(codes, (size_t) 8 * n);
        for (int g = 0; g < 5 * n / 64; ++g) {
            double amax = 0;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, (double) std::fabs((*x)[(size_t) g * 64 + i]));
            for (int i = 0; i < 64; ++i) off = std::max(off, std::fabs((*x)[(size_t) g * 64 + i] / (amax / 127) - c[(size_t) 3 * n + g * 64 + i]));
        }
    }
    check(off < 0.57, "int8 cells within half a step (and the scale's fp16 rounding)", off, off / 127);

    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        for (const int rows : {1, 3, 7}) {
            clear(), run(0, rows, true);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 2000; ++i) delta({d_raw, d_gate, d_coef, d_conv, d_dt, d_a, d_gamma, pos, state, ring, act}, rows, true, nullptr);
            cudaDeviceSynchronize();
            std::printf("delta product, %d rows: %.2f us a call\n", rows, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000);
        }
    }
    return g_failures ? 1 : 0;
}
