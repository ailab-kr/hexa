// src/models/dory2/model.cpp - the Dory 2 pack (tools/convert/checkpoint_dory2.py writes it), its weights on the card and
// what the sessions share.
#include "models/dory2/drafter.hpp"
#include "models/dory2/model.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::dory2 {
namespace {

constexpr int kTypeF32 = 0, kTypeI32 = 26, kTypeBf16 = 30, kTypeFp8 = 44, kTypeNvfp4Planes = 45;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGraphRoom = 256 * kMiB;   // the windows' graphs and the kernels' modules

}  // namespace

std::string check_geometry(const Geometry& g) {
    if (g.n_in < 1 || g.n_loop < 1 || g.n_out < 1 || (int) g.pattern.size() != g.layers()) return "the layer blocks do not cover the layer pattern";
    if (g.pattern.find_first_not_of("M*-") != std::string::npos) return "an unknown layer kind in the pattern " + g.pattern;
    if (g.context_length < 1024) return "no context length";
    return {};
}

std::string check_draft(const DraftGeometry& d) {
    if (d.layers < 1 || d.layers > 16 || d.words < 1 || d.words > kVocab || !(d.eps > 0) || !(d.embd_scale > 0)) return "the drafter's settings are incomplete";
    if (d.width != kDraftWidth || d.block != kBlock || d.window != kDraftWindow || d.head_dim != kDraftHead || d.rope_theta != 10000.0f)
        return "a drafter of a shape this engine does not run";
    return {};
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const core::Json& meta = p.file.meta();
    const core::Json *arch = meta.get("arch"), *kv = meta.get("gguf_kv"), *tj = meta.get("tensors");
    if (!arch || !arch->is_string() || arch->s != kArch) {
        err = path + ": not a dory2 pack";
        return false;
    }
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    const auto num = [&](const char* k) {
        const core::Json* j = kv->get(std::string("dory2.") + k);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    g.n_in = (int) num("input_layers"), g.n_loop = (int) num("loop_layers"), g.n_out = (int) num("output_layers");
    g.context_length = (int64_t) num("context_length");
    if (const core::Json* j = kv->get("dory2.layer_pattern"); j && j->is_string()) g.pattern = j->s;
    err = check_geometry(g);
    if (err.empty() && ((int) num("embedding_length") != kEmbd || (int) num("feed_forward_length") != kFf || (int) num("vocab_size") != kVocab))
        err = "a width this engine does not run";
    if (!err.empty()) {
        err = path + ": " + err;
        return false;
    }
    const auto add = [&](const core::Json& tensors, const char* section) {
      const core::ModelFile::Section* sec = p.file.find(section);
      for (const auto& [name, t] : tensors.members) {
        const core::Json *type = t.get("type_id"), *off = t.get("offset"), *bytes = t.get("bytes"), *shape = t.get("shape");
        if (!type || !off || !bytes || !shape || !sec) {
            err = path + ": tensor " + name + " is incomplete";
            return false;
        }
        TensorRef r;
        r.type = (int) type->num();
        for (const core::Json& d : shape->items) r.shape.push_back(d.u64());
        r.bytes = bytes->u64();
        if (off->u64() > sec->bytes || r.bytes > sec->bytes - off->u64()) {
            err = path + ": tensor " + name + " lies past the file";
            return false;
        }
        r.offset = sec->offset + off->u64();
        p.tensors.emplace(name, std::move(r));
      }
      return true;
    };
    if (!add(*tj, "gguf")) return false;
    const core::Json* dj = meta.get("draft");
    if (!dj) return true;
    const auto set = [&](const char* k) {
        const core::Json* j = dj->get(k);
        return j && j->is_number() ? j->num() : 0.0;
    };
    DraftGeometry& d = p.draft;
    d.layers = (int) set("layers"), d.width = (int) set("width"), d.block = (int) set("block"), d.window = (int) set("window"), d.head_dim = (int) set("head_dim");
    d.words = (int) set("words"), d.embd_scale = (float) set("embd_scale"), d.eps = (float) set("eps"), d.rope_theta = (float) set("rope_theta");
    const core::Json* dt = dj->get("tensors");
    err = dt && dt->is_object() ? check_draft(d) : "the drafter has no tensors";
    if (!err.empty()) {
        err = path + ": " + err;
        return false;
    }
    return add(*dt, "draft");
}

Dory2Model::Dory2Model() = default;
Dory2Model::~Dory2Model() {
    if (stream_) cudaStreamDestroy(stream_);
    for (void* p : dev_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Dory2Model::device_buf(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

bool Dory2Model::vec(const std::string& name, int64_t n, core::LoadPlan& reads, const float*& out, std::string& err) {
    const auto it = pack_.tensors.find(name);
    if (it == pack_.tensors.end() || it->second.type != kTypeF32 || it->second.bytes != (uint64_t) n * 4) {
        err = name + (it == pack_.tensors.end() ? " is missing" : " is not F32 [" + std::to_string(n) + "]");
        return false;
    }
    void* p = device_buf(it->second.bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem i;
    i.file = file_, i.off = it->second.offset, i.bytes = it->second.bytes, i.dev = p, i.device = device_;
    reads.add(i);
    out = static_cast<const float*>(p);
    weight_bytes_ += it->second.bytes;
    return true;
}

bool Dory2Model::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, Mat& m, std::string& err) {
    const auto it = pack_.tensors.find(name + ".weight");
    if (it == pack_.tensors.end() || it->second.shape != std::vector<uint64_t>{(uint64_t) K, (uint64_t) rows}) {
        err = name + ".weight" + (it == pack_.tensors.end() ? " is missing" : " has another shape");
        return false;
    }
    const TensorRef& t = it->second;
    uint64_t want = 0;
    if (t.type == kTypeNvfp4Planes) m.fmt = wg::Format::Nvfp4, want = kernels::nvfp4p::bytes(rows, K);
    else if (t.type == kTypeFp8) m.fmt = wg::Format::F8, want = (uint64_t) rows * K;
    else if (t.type == kTypeBf16) m.fmt = wg::Format::Bf16, want = (uint64_t) rows * K * 2;
    if (want == 0 || t.bytes != want) {
        err = name + ".weight: type " + std::to_string(t.type) + " of " + std::to_string(t.bytes) + " bytes is not one this engine reads";
        return false;
    }
    void* p = device_buf(want);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem i;
    i.file = file_, i.off = t.offset, i.bytes = want, i.dev = p, i.device = device_;
    reads.add(i);
    m.w = static_cast<const uint8_t*>(p), m.rows = rows, m.K = K;
    weight_bytes_ += want;
    if (m.fmt == wg::Format::Bf16) return true;
    return m.fmt == wg::Format::F8 ? vec(name + ".scale", rows, reads, m.rs, err) : vec(name + ".scale", 1, reads, m.scale, err);
}

bool Dory2Model::load_drafter(core::LoadPlan& reads, std::string& err) {
    const DraftGeometry& d = pack_.draft;
    auto w = std::make_unique<DraftWeights>();
    w->words = d.words, w->embd_scale = d.embd_scale, w->eps = d.eps;
    const int64_t D = kDraftWidth, E = kEmbd;
    const auto it = pack_.tensors.find("draft.slot");
    if (it == pack_.tensors.end() || it->second.type != kTypeI32 || it->second.bytes != (uint64_t) kVocab * 4) {
        err = "draft.slot is not I32 [" + std::to_string(kVocab) + "]";
        return false;
    }
    std::vector<int32_t> slot((size_t) kVocab);   // read here: a row past the head must not reach the card
    int32_t* on_card = static_cast<int32_t*>(device_buf(slot.size() * 4));
    if (!platform::pread_all(fd_, slot.data(), slot.size() * 4, it->second.offset) ||
        std::any_of(slot.begin(), slot.end(), [&](int32_t s) { return s < -1 || s >= d.words; })) {
        err = "draft.slot does not fit the drafter's head";
        return false;
    }
    if (!on_card || core::device_copy(on_card, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading draft.slot";
        return false;
    }
    w->slot = on_card, weight_bytes_ += slot.size() * 4;
    bool ok = mat("draft.ctx_rows", D, E, reads, w->ctx_rows, err) && mat("draft.ctx_embd", D, E, reads, w->ctx_embd, err) &&
              mat("draft.out", E, D, reads, w->out, err) && mat("draft.head", d.words, E, reads, w->head, err) &&
              mat("draft.step_embd", D, E, reads, w->step_embd, err) && mat("draft.step_gate", 2 * D, D, reads, w->step_gate, err) &&
              mat("draft.step_up", 2 * D, D, reads, w->step_up, err) && mat("draft.step_down", D, 2 * D, reads, w->step_down, err) &&
              vec("draft.ctx_norm", D, reads, w->ctx_norm, err) && vec("draft.out_norm", D, reads, w->out_norm, err) &&
              vec("draft.step_norm", D, reads, w->step_norm, err) && vec("draft.mask", kBlock * D, reads, w->mask, err);
    w->layers.resize((size_t) d.layers);
    for (int l = 0; ok && l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "draft.layers." + std::to_string(l) + ".";
        ok = mat(b + "q", D, D, reads, L.q, err) && mat(b + "k", D, D, reads, L.k, err) && mat(b + "v", D, D, reads, L.v, err) &&
             mat(b + "ctx_k", D, D, reads, L.ctx_k, err) && mat(b + "ctx_v", D, D, reads, L.ctx_v, err) && mat(b + "o", D, D, reads, L.o, err) &&
             mat(b + "gate", 3 * D, D, reads, L.gate, err) && mat(b + "up", 3 * D, D, reads, L.up, err) && mat(b + "down", D, 3 * D, reads, L.down, err) &&
             vec(b + "attn_norm", D, reads, L.attn_norm, err) && vec(b + "ffn_norm", D, reads, L.ffn_norm, err) &&
             vec(b + "q_norm", kDraftHead, reads, L.q_norm, err) && vec(b + "k_norm", kDraftHead, reads, L.k_norm, err);
        if (ok && (L.k.fmt != L.v.fmt || L.ctx_k.fmt != L.ctx_v.fmt || L.gate.fmt != L.up.fmt)) err = b + "*: one product's matrices in two formats", ok = false;
    }
    if (ok && w->step_gate.fmt != w->step_up.fmt) err = "draft.step_*: one product's matrices in two formats", ok = false;
    if (ok) draft_ = std::move(w);
    return ok;
}

// a * b on the card, once at load: a gate folded into a matrix's row scales
const float* Dory2Model::folded(const float* a, const float* b, int n) {
    std::vector<float> x((size_t) n), y((size_t) n);
    float* d = static_cast<float*>(device_buf((size_t) n * 4));
    if (!d || cudaMemcpy(x.data(), a, (size_t) n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(y.data(), b, (size_t) n * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return nullptr;
    for (int i = 0; i < n; ++i) x[(size_t) i] *= y[(size_t) i];
    return core::device_copy(d, x.data(), (size_t) n * 4, cudaMemcpyHostToDevice) == cudaSuccess ? d : nullptr;
}

namespace {
size_t scratch_bytes(int64_t context) {
    const size_t R = kChunk;
    const size_t floats = R * (kConvChannels + kEmbd + kCoefs + kFf) + 9 * R * kEmbd + kVocab +
                          kernels::gqa_decode_scratch_floats(context + kChunk, kChunk, kHeads, kHeadDim);
    return floats * 4 + 2 * R * kFf * 2;
}
}  // namespace

uint64_t session_bytes(const Geometry& g, int loops, int64_t context, bool int8) {
    uint64_t n = (uint64_t) kRows * kVocab * 4 * 2;   // the last window's logits, and the log probabilities' scratch
    for (int l = 0; l < g.layers(); ++l) {
        const uint64_t copies = l >= g.n_in && l < g.n_in + g.n_loop ? (uint64_t) loops : 1;
        const uint64_t vals = (uint64_t) context * kKvHeads * kHeadDim * 2;
        if (g.pattern[(size_t) l] == 'M') n += copies * (kStates * kStateFloats + (uint64_t) kRing * kConvChannels) * 4;
        if (g.pattern[(size_t) l] == '*') n += copies * (int8 ? vals + vals / 64 * 2 : vals * 2);
    }
    return n;
}

model::Result Dory2Model::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "dory2: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return fail(err);
    const Geometry& g = pack_.geo;
    cudaGetDevice(&device_);
    loops_ = req.loops > 0 ? req.loops : kDefaultLoops;
    spec_ = std::min(req.spec, kRows);
    int8_ = req.kv != "fp16";
    ctx_ = req.max_context;
    if (ctx_ < 1024 || ctx_ > g.context_length) return fail("--max-context " + std::to_string(ctx_) + " is outside 1,024 .. " + std::to_string(g.context_length));
    desc_.arch = kArch, desc_.n_layers = g.layers(), desc_.n_embd = kEmbd, desc_.n_vocab = kVocab, desc_.context_length = g.context_length;
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    file_ = reads.file_fd(fd_);

    // the embedding stays in page-locked host memory: a window reads a few of its rows
    const auto em = pack_.tensors.find("token_embd.weight");
    if (em == pack_.tensors.end() || em->second.type != kTypeBf16 || em->second.bytes != (uint64_t) kVocab * kEmbd * 2) return fail("token_embd.weight is not BF16");
    void* host = nullptr;
    if (cudaMallocHost(&host, em->second.bytes) != cudaSuccess) return fail("no page-locked memory for the embedding");
    pinned_.push_back(host);
    embd_ = static_cast<uint16_t*>(host), host_bytes_ = em->second.bytes;
    core::LoadItem e;
    e.file = file_, e.off = em->second.offset, e.bytes = em->second.bytes, e.host = static_cast<uint8_t*>(host);
    reads.add(e);

    if (!mat("output", kVocab, kEmbd, reads, head_, err) || !vec("output_norm.weight", kEmbd, reads, out_norm, err) ||
        !vec("loop_norm.weight", kEmbd, reads, loop_norm, err) || !vec("loop_alpha", kEmbd, reads, alpha, err) ||
        !vec("loop_update.bias", kEmbd, reads, pb, err) || !mat("loop_update", kEmbd, kEmbd, reads, loop_p_, err))
        return fail(err);
    layers_.resize((size_t) g.layers());
    for (int l = 0; l < g.layers(); ++l) {
        Layer& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.kind = g.pattern[(size_t) l];
        bool ok = vec(b + "norm", kEmbd, reads, w.norm, err);
        if (w.kind == '-') {
            ok = ok && mat(b + "ffn_up", kFf, kEmbd, reads, w.up, err) && mat(b + "ffn_down", kEmbd, kFf, reads, w.o, err);
        } else if (w.kind == '*') {
            const int64_t kv = kKvHeads * kHeadDim;
            ok = ok && mat(b + "attn_q", kEmbd, kEmbd, reads, w.q, err) && mat(b + "attn_k", kv, kEmbd, reads, w.k, err) &&
                 mat(b + "attn_v", kv, kEmbd, reads, w.v, err) && mat(b + "attn_output", kEmbd, kEmbd, reads, w.o, err);
        } else {
            const int64_t key = kKeyHeads * kKeyDim;
            ok = ok && mat(b + "delta_q", key, kEmbd, reads, w.q, err) && mat(b + "delta_k", 3 * key, kEmbd, reads, w.k, err) &&
                 mat(b + "delta_v", 3 * kEmbd, kEmbd, reads, w.v, err) && mat(b + "delta_gate", kEmbd, kEmbd, reads, w.z, err) &&
                 mat(b + "delta_coef", kCoefs, kEmbd, reads, w.coef, err) && mat(b + "delta_output", kEmbd, kEmbd, reads, w.o, err) &&
                 vec(b + "delta_dt", kValueHeads, reads, w.dt, err) && vec(b + "delta_a", kValueHeads, reads, w.a, err) &&
                 vec(b + "delta_gamma", kEmbd, reads, w.gamma, err) && vec(b + "delta_conv", (int64_t) kConvChannels * kConvTaps, reads, w.conv, err);
        }
        if (l >= g.n_in) ok = ok && mat(b + "adapter_down", kAdapter, kEmbd, reads, w.ad, err) && mat(b + "adapter_up", kEmbd, kAdapter, reads, w.au, err);
        if (!ok) return fail(err);
    }
    if (pack_.draft.layers > 0 && spec_ >= 2 && !load_drafter(reads, err)) return fail(err);
    for (const int K : {loops_, 1}) {   // the target's loops, and the drafts' one
        if (K == 1 && loops_ > 1 && (spec_ < 2 || draft_)) break;
        for (int k = 0; k < K; ++k) {
            const std::string b = "loop." + std::to_string(K) + "." + std::to_string(k) + ".";
            Seam& e2 = seam_[{K, k}];
            if (e2.g) continue;
            if (!vec(b + "gamma", kEmbd, reads, e2.g, err) || !vec(b + "beta", kEmbd, reads, e2.b, err) || !vec(b + "mix", kEmbd, reads, e2.mix, err) ||
                !vec(b + "exit", kEmbd, reads, e2.exit, err))
                return fail(err);
            for (int l = g.n_in; l < g.n_in + g.n_loop + (k == K - 1 ? g.n_out : 0); ++l) {
                const std::string c = b + "blk." + std::to_string(l) + ".";
                Cond& d = cond_[{K, k, l}];
                auto& gate = gates_[{K, k, l}];
                if (!vec(c + "gamma", kEmbd, reads, d.g, err) || !vec(c + "beta", kEmbd, reads, d.b, err) || !vec(c + "gate", kEmbd, reads, gate.first, err) ||
                    !vec(c + "adapter_gate", kAdapter, reads, gate.second, err))
                    return fail(err);
            }
        }
    }
    size_t free_b = 0, total_b = 0;
    core::gpu_mem_info(&free_b, &total_b);
    const uint64_t need = scratch_bytes(ctx_) + (uint64_t) std::max(req.sessions, 1) * (session_bytes(g, loops_, ctx_, int8_) + (draft_ ? draft_session_bytes(*draft_) : 0)) + kGraphRoom +
                          (req.vram_reserve_given ? (uint64_t) std::max(req.vram_reserve_mib, 0) * kMiB : 0);
    if (need > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(ctx_) + " needs " + std::to_string(need >> 20) + " MiB, " +
                                                            std::to_string(free_b >> 20) + " MiB available; lower --max-context")};
    basalt::log::info("basalt dory2", "weights: %.2f GiB on the card, the embedding's %.2f GiB in page-locked RAM; %d loops, context %lld x %d, %s KV",
                      (double) weight_bytes_ / 1073741824.0, (double) host_bytes_ / 1073741824.0, loops_, (long long) ctx_, std::max(req.sessions, 1),
                      int8_ ? "int8" : "fp16");
    return {};
}

model::Result Dory2Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "dory2: " + e}; };
    if (cudaStreamCreate(&stream_) != cudaSuccess) return fail("cannot create a stream");
    for (auto& [key, d] : cond_) {
        const Layer& w = layers_[(size_t) std::get<2>(key)];
        const auto& gate = gates_.at(key);
        d.gate = gate.first;
        if (w.o.rs && !(d.o_rs = folded(w.o.rs, gate.first, kEmbd))) return fail("out of device memory");
        if (!w.ad.rs) return fail("the loop adapters are FP8 in a dory2 pack");
        if (!(d.ad_rs = folded(w.ad.rs, gate.second, kAdapter))) return fail("out of device memory");
    }
    gates_.clear();
    bool ok = true;
    const auto f = [&](size_t n) {
        void* p = device_buf(n * 4);
        ok = ok && p;
        return static_cast<float*>(p);
    };
    const size_t R = kChunk;
    x_.raw = f(R * kConvChannels), x_.gate = f(R * kEmbd), x_.coef = f(R * kCoefs), x_.up = f(R * kFf);
    for (float** p : {&x_.y, &x_.y2, &x_.xn, &x_.x, &x_.s, &x_.li, &x_.p, &x_.attn, &x_.hin}) *p = f(R * kEmbd);
    x_.dlogits = f(kVocab);
    x_.attn_scr = f(kernels::gqa_decode_scratch_floats(ctx_ + kChunk, kChunk, kHeads, kHeadDim));
    x_.act = reinterpret_cast<uint16_t*>(f(R * kFf / 2)), x_.act2 = reinterpret_cast<uint16_t*>(f(R * kFf / 2));
    x_.tok = reinterpret_cast<int32_t*>(f(R)), x_.pos = reinterpret_cast<int32_t*>(f(4));
    // the products' own scratch: the largest any of them asks for, for a whole chunk's row groups
    const auto need = [&](std::initializer_list<const Mat*> ms) {
        wg::Call c;
        c.fmt = (*ms.begin())->fmt, c.K = (*ms.begin())->K, c.n = 0;
        for (const Mat* m : ms) c.m[c.n].w = m->w, c.m[c.n].rows = m->rows, c.m[c.n].scale = m->scale, c.m[c.n].row_scales = m->rs, ++c.n;
        if (c.fmt == wg::Format::F8) return;
        size_t pf = 0, tk = 0;
        wg::workspace_need(c, pf, tk);
        x_.ws.partial_floats = std::max(x_.ws.partial_floats, pf), x_.ws.tickets_n = std::max(x_.ws.tickets_n, tk);
    };
    for (const Layer& w : layers_) {
        std::vector<const Mat*> in;
        for (const Mat* m : {&w.q, &w.k, &w.v, &w.z, &w.coef, &w.up, &w.o, &w.ad, &w.au})
            if (m->w) need({m});
        for (const Mat* m : {&w.v, &w.k, &w.q, &w.z, &w.coef})
            if (m->w && m->fmt == wg::Format::Nvfp4) in.push_back(m);
        for (size_t i = 0; i + 1 < in.size(); i += wg::kMaxMatrices) {
            if (i + 2 < in.size()) need({in[i], in[i + 1], in[i + 2]});
            else need({in[i], in[i + 1]});
        }
    }
    need({&head_}), need({&loop_p_});
    const size_t groups = (kChunk + wg::kRows - 1) / wg::kRows;
    x_.ws.partial_floats *= groups, x_.ws.tickets_n *= groups;
    x_.ws.partial = f(std::max<size_t>(1, x_.ws.partial_floats)), x_.ws.tickets = reinterpret_cast<int32_t*>(f(std::max<size_t>(1, x_.ws.tickets_n)));
    if (!ok || cudaMemset(x_.ws.tickets, 0, std::max<size_t>(1, x_.ws.tickets_n) * 4) != cudaSuccess) return fail("out of device memory for the windows' scratch");
    if (draft_) {
        draft_x_ = std::make_unique<DraftScratch>();
        if (!lay_draft(*draft_, *draft_x_, [this](size_t n) { return device_buf(n); })) return fail("out of device memory for the drafter's scratch");
    }
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return fail(err);
        sessions.push_back(std::move(s));
    }
    return {};
}

}  // namespace basalt::models::dory2
