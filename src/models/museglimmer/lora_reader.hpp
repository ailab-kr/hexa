// Read a single adapter on the host before placing the model on the card.
#pragma once
#include "basalt/artifact/gguf_reader.hpp"
#include "lora.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::models::museglimmer::lora {
inline std::vector<float> read(const std::string& path) {
    GgufFile file(path);
    const auto& meta = file.metadata();
    if (file.is_virtual() || file.tensors().size() != 4 * count ||
        meta.at("general.architecture").s != "muse-glimmer" || meta.at("general.type").s != "adapter" ||
        meta.at("adapter.type").s != "lora" || meta.at("adapter.lora.alpha").f != 16)
        throw std::runtime_error("expected a MAGMA Glimmer Q/V adapter with alpha 16");
    std::vector<float> out(floats * count);
    float* dst = out.data();
    auto copy = [&](const std::string& name, uint64_t cols, uint64_t rows, bool rotary = false) {
        const auto* t = file.find(name);
        const uint64_t bytes = cols * rows * sizeof(float);
        if (!t || t->type != 0 || t->shape != std::vector<uint64_t>{cols, rows} ||
            file.data_start() > file.file_size() || t->offset > file.file_size() - file.data_start() ||
            bytes > file.file_size() - file.data_start() - t->offset)
            throw std::runtime_error("missing or incompatible F32 tensor " + name);
        const auto* src = file.tensor_data(*t);
        for (uint64_t i = 0; i < rows; ++i) {
            // GGUF Q pairs are interleaved. Hexa stores both half-heads consecutively.
            const auto j = rotary ? i / 128 * 128 + (i % 64) * 2 + (i % 128) / 64 : i;
            std::memcpy(dst, src + j * cols * sizeof(float), cols * sizeof(float));
            dst += cols;
        }
    };
    for (int i = 0; i < count; ++i) {
        const auto prefix = "blk." + std::to_string(first + i * step) + ".attn_";
        copy(prefix + "q.weight.lora_a", E, R);
        copy(prefix + "q.weight.lora_b", R, Q, true);
        copy(prefix + "v.weight.lora_a", E, R);
        copy(prefix + "v.weight.lora_b", R, V);
    }
    for (float v : out)
        if (!std::isfinite(v)) throw std::runtime_error("non-finite MAGMA adapter weight");
    return out;
}
}  // namespace basalt::models::museglimmer::lora
