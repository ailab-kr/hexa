// Verify the full packed plane, including unchanged gates and keys.
#include "models/museglimmer/lora.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::museglimmer::lora;

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> randf(-0.1f, 0.1f);
    for (const int n : {1, 17, 128}) {
        std::vector<float> w(floats), x(n * E), norm(E), y(n * stride);
        for (auto* a : {&w, &x, &norm, &y})
            for (auto& f : *a) f = randf(rng);
        for (float& f : norm) f += 1;
        auto got = y;
        float* dw = nullptr;
        if (cudaMalloc(&dw, (floats + n * E + E + n * stride + n * 2 * R) * sizeof(float)) != cudaSuccess) return 1;
        float *dx = dw + floats, *dn = dx + n * E, *dy = dn + E, *tmp = dy + n * stride;
        auto upload = [](float* d, const std::vector<float>& h) {
            return cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        };
        if (!upload(dw, w) || !upload(dx, x) || !upload(dn, norm) || !upload(dy, y)) return 1;
        apply(dw, dx, dn, eps, tmp, dy, n, nullptr);
        if (cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        double worst = 0;
        for (int row = 0; row < n; ++row) {
            const float* in = x.data() + row * E;
            double ss = 0;
            for (int i = 0; i < E; ++i) ss += double(in[i]) * in[i];
            const float* a = w.data();
            for (int width : {Q, V}) {
                double u[R] = {};
                for (double& v : u)
                    for (int i = 0; i < E; ++i) v += double(in[i]) * norm[i] * *a++;
                for (int i = 0; i < width; ++i) {
                    double dot = 0;
                    for (double v : u) dot += v * *a++;
                    y[row * stride + (width == Q ? 0 : stride - V) + i] += float(2 * dot / std::sqrt(ss / E + eps));
                }
            }
        }
        for (size_t i = 0; i < y.size(); ++i) {
            const double err = std::abs(double(got[i]) - y[i]);
            if (!std::isfinite(err) || (i % stride >= Q && i % stride < stride - V && err != 0)) return 1;
            worst = std::max(worst, err);
        }
        cudaEvent_t start, stop;
        if (cudaEventCreate(&start) || cudaEventCreate(&stop) || cudaEventRecord(start)) return 1;
        for (int i = 0; i < 100; ++i) apply(dw, dx, dn, eps, tmp, dy, n, nullptr);
        float ms = 0;
        if (cudaEventRecord(stop) || cudaEventSynchronize(stop) || cudaEventElapsedTime(&ms, start, stop)) return 1;
        std::printf("rows %d max_abs %.8g us %.3f logical GB/s %.2f\n", n, worst, ms * 10,
                    (floats + (n + 1) * E + 2 * n * (Q + V)) * sizeof(float) / (ms * 1e4));
        if (cudaEventDestroy(start) || cudaEventDestroy(stop) || cudaFree(dw) || worst > 1e-5) return 1;
    }
    return 0;
}
