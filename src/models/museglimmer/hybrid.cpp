// src/models/museglimmer/hybrid.cpp - a pack whose MLP matrices come from a GGUF (--ffn-gguf): its embedding in host memory,
// and the MAGMA Q/V adapter such a pack can carry (--lora).
#include "models/museglimmer/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "models/museglimmer/lora_reader.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace basalt::models::museglimmer {

namespace {
constexpr int kTypeNvfp4Planes = 45;
}  // namespace

bool MuseGlimmerModel::embed_stage_init(EmbedStage& s, int rows) const {
    namespace np = basalt::kernels::nvfp4p;
    const size_t nb = np::bytes(rows, geo().n_embd);
    cudaEvent_t ev = nullptr;
    void *dev = nullptr, *host = nullptr, *iota = nullptr;
    if (cudaMalloc(&dev, nb) != cudaSuccess || cudaMalloc(&iota, (size_t) rows * 4) != cudaSuccess || cudaMallocHost(&host, nb) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    std::memset(host, 0, nb);
    cudaMemset(dev, 0, nb);
    std::vector<int32_t> t((size_t) rows);
    for (int i = 0; i < rows; ++i) t[(size_t) i] = i;
    cudaMemcpy(iota, t.data(), t.size() * 4, cudaMemcpyHostToDevice);
    s.dev = (uint8_t*) dev, s.host = (uint8_t*) host, s.iota = (int32_t*) iota, s.ev = ev, s.rows = rows;
    return true;
}

void MuseGlimmerModel::embed_stage(EmbedStage& s, const int32_t* tokens, int n, cudaStream_t st) const {
    namespace np = basalt::kernels::nvfp4p;
    const int64_t K = geo().n_embd, V = embd_.rows, half = K / 2, g4 = K / 64;
    cudaEventSynchronize((cudaEvent_t) s.ev);
    const uint8_t* src = embd_host_.data();
    const uint8_t* ssc = src + np::scale_offset(V, K);
    uint8_t* dsc = s.host + np::scale_offset(s.rows, K);
    n = std::min(n, s.rows);
    for (int i = 0; i < n; ++i) {
        int64_t r = tokens[i];
        if (r < 0 || r >= V) r = 0;
        std::memcpy(s.host + (size_t) i * half, src + (size_t) r * half, (size_t) half);
        const uint8_t* a = ssc + (size_t) (r / 128) * g4 * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4;
        uint8_t* b = dsc + (size_t) (i / 128) * g4 * 512 + (i & 31) * 16 + ((i & 127) >> 5) * 4;
        for (int64_t j = 0; j < g4; ++j) std::memcpy(b + j * 512, a + j * 512, 4);
    }
    cudaMemcpyAsync(s.dev, s.host, np::bytes(s.rows, K), cudaMemcpyHostToDevice, st);
    cudaEventRecord((cudaEvent_t) s.ev, st);
}

// The embedding's planes stay in host memory: a call's rows are gathered to the card (embed_stage).
bool MuseGlimmerModel::load_hybrid_embd(core::LoadPlan& reads, int file, std::string& err) {
    const int64_t E = pack_.geo.n_embd, Vr = pack_.geo.vocab_rows();
    const TensorRef* t = pack_.find("token_embd.weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) basalt::kernels::nvfp4p::bytes(Vr, E)) {
        err = "token_embd.weight is not NVFP4_PLANES";
        return false;
    }
    embd_host_.resize(t->bytes);
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.host = embd_host_.data();
    reads.add(it);
    embd_.w = nullptr, embd_.rows = Vr, embd_.K = E;
    embd_.scale = small_f32("token_embd.scale", reads, file, err);
    return embd_.scale != nullptr;
}

bool MuseGlimmerModel::read_lora(const std::string& path, std::vector<float>& factors, std::string& err) const {
    const Geometry& g = pack_.geo;
    if (pack_.overlay.empty() || pack_.mx8 || g.n_embd != lora::E || g.n_head != 32 || g.hd != 128 ||
        (int64_t) g.n_kv * g.hd != lora::V || g.n_layers <= lora::first + (lora::count - 1) * lora::step) {
        err = "--lora requires the Glimmer 1.5 30B NVFP4 pack with --ffn-gguf";
        return false;
    }
    try {
        factors = lora::read(path);
    } catch (const std::exception& e) {
        err = std::string("--lora: ") + e.what();
        return false;
    }
    basalt::log::info("basalt museglimmer", "MAGMA Q/V LoRA rank 8: %s", path.c_str());
    return true;
}

// Layer l's factors on its card, when the adapter has some for it.
bool MuseGlimmerModel::place_lora(int l, const std::vector<float>& factors, LayerWeights& w, std::string& err) {
    const int offset = l - lora::first;
    if (factors.empty() || offset < 0 || offset >= lora::count * lora::step || offset % lora::step != 0) return true;
    const core::OnDevice on(load_dev_);
    constexpr size_t bytes = lora::floats * sizeof(float);
    auto* dst = static_cast<float*>(device_buf(bytes));
    if (!dst || cudaMemcpy(dst, factors.data() + offset / lora::step * lora::floats, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cannot upload LoRA factors for blk." + std::to_string(l) + ".";
        return false;
    }
    w.adapter = dst;
    weight_bytes_ += bytes;
    return true;
}

}  // namespace basalt::models::museglimmer
