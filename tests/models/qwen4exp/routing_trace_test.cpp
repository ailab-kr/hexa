#include "models/qwen4exp/load/routing_trace.hpp"

#include <cstdio>
#include <cstring>

int main() {
    using basalt::models::qwen4exp::engine_local::RoutingTrace;
    auto* file = std::tmpfile();
    if (!file) return 1;
    const int32_t ids[] = {3, 5, 4, 1, 2, 0};
    const float weights[] = {0.75f, 0.25f};
    RoutingTrace trace;
    trace.write(file, 2, 1, 2, ids, weights);
    trace.write(file, 3, 3, 2, ids, nullptr);
    if (trace.failed || trace.records != 4) return 2;
    std::rewind(file);
    for (int row = 0; row < 4; ++row) {
        int32_t data[4];
        float w[2];
        if (std::fread(data, sizeof data, 1, file) != 1 || std::fread(w, sizeof w, 1, file) != 1) return 3;
        if (data[0] != (row ? 3 : 2) || data[1] != 2) return 4;
        if (std::memcmp(data + 2, ids + (row ? row - 1 : 0) * 2, 2 * sizeof(int32_t))) return 5;
        if (row ? (w[0] != 0.f || w[1] != 0.f) : std::memcmp(w, weights, sizeof w) != 0) return 6;
    }
    if (std::fgetc(file) != EOF || std::fclose(file) != 0) return 7;
    return 0;
}
