// src/models/dory2/drafter.cpp - the block drafter's passes (drafter.hpp): its context rows, a block, the steps between drafts.
#include "models/dory2/drafter.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/pdl.hpp"

#include <algorithm>

namespace basalt::models::dory2 {

namespace bk = basalt::kernels;

namespace {
constexpr int kStep = 256;   // the context rows a pass takes at most

wg::Matrix matrix(const Mat& m, float* y) {
    wg::Matrix w;
    w.w = m.w, w.rows = m.rows, w.scale = m.scale, w.y = y, w.ld_y = m.rows, w.row_scales = m.rs;
    return w;
}
}  // namespace

bool lay_draft(const DraftWeights& w, DraftScratch& s, const std::function<void*(size_t)>& device) {
    const auto need = [&](std::initializer_list<const Mat*> ms, bool swiglu = false) {
        wg::Call c;
        c.fmt = (*ms.begin())->fmt, c.K = (*ms.begin())->K, c.n = 0;
        if (swiglu) c.epi = wg::Epilogue::SwiGLU;
        for (const Mat* m : ms) c.m[c.n++] = matrix(*m, nullptr);
        if (c.fmt == wg::Format::F8) return;
        size_t pf = 0, tk = 0;
        wg::workspace_need(c, pf, tk);
        s.ws.partial_floats = std::max(s.ws.partial_floats, pf), s.ws.tickets_n = std::max(s.ws.tickets_n, tk);
    };
    for (const Mat* m : {&w.ctx_rows, &w.ctx_embd, &w.out, &w.head, &w.step_embd, &w.step_down}) need({m});
    need({&w.step_gate, &w.step_up}, true);
    for (const DraftLayer& l : w.layers)
        need({&l.q}), need({&l.k, &l.v}), need({&l.ctx_k, &l.ctx_v}), need({&l.o}), need({&l.gate, &l.up}, true), need({&l.down});
    const size_t groups = (kStep + wg::kRows - 1) / wg::kRows;
    s.ws.partial_floats = std::max<size_t>(1, s.ws.partial_floats * groups), s.ws.tickets_n = std::max<size_t>(1, s.ws.tickets_n * groups);
    bool ok = true;
    const auto f = [&](size_t n) {
        void* p = device(n * 4);
        ok = ok && p;
        return static_cast<float*>(p);
    };
    const size_t D = kDraftWidth;
    s.ctx = f(kStep * D), s.k = f(kStep * D), s.v = f(kStep * D), s.q = f(kBlock * D), s.h = f(kBlock * D), s.y = f(kEmbd), s.step = f(D);
    s.scores = f((size_t) w.words), s.logits = f(kVocab);
    s.act = reinterpret_cast<uint16_t*>(f((size_t) kStep * kEmbd / 2)), s.act2 = reinterpret_cast<uint16_t*>(f((size_t) kStep * kEmbd / 2));
    s.tok = reinterpret_cast<int32_t*>(f(kStep)), s.pos = reinterpret_cast<int32_t*>(f(4));
    s.ws.partial = f(s.ws.partial_floats), s.ws.tickets = reinterpret_cast<int32_t*>(f(s.ws.tickets_n));
    return ok && cudaMemset(s.ws.tickets, 0, s.ws.tickets_n * 4) == cudaSuccess;
}

uint64_t draft_session_bytes(const DraftWeights& w) { return (uint64_t) kDraftCells * 2 * (kEmbd + 2 * w.layers.size() * kDraftWidth); }

bool Drafter::init(const std::function<void*(size_t)>& device) {
    rows_ = static_cast<uint16_t*>(device((size_t) kDraftCells * kEmbd * 2));
    bool ok = rows_ != nullptr;
    for (size_t l = 0; l < w_.layers.size(); ++l) {
        k_.push_back(static_cast<uint16_t*>(device((size_t) kDraftCells * kDraftWidth * 2)));
        v_.push_back(static_cast<uint16_t*>(device((size_t) kDraftCells * kDraftWidth * 2)));
        ok = ok && k_.back() && v_.back();
    }
    return ok;
}

void Drafter::note(const int32_t* tokens, int64_t pos, int T) {
    if (pos == 0 || pos > end_ || pos < from_) restart(pos);
    for (int t = 0; t < T; ++t) tok_[(pos + t) % kDraftCells] = tokens[t];
    end_ = pos + T;
    done_ = std::min(done_, pos);
    from_ = std::max(from_, end_ - kDraftCells);
}

bool Drafter::run(int kind, int n, const std::function<void()>& body, std::string& err) {
    core::CapturedGraph& g = graphs_[{kind, n}];
    if (!g.valid()) {
        if (!g.begin(st_, err)) return false;
        body();
        if (!g.end(st_, err)) return false;
    }
    return g.launch(st_, err);
}

void Drafter::position(int64_t pos, int64_t from) {   // the runtime reads small host copies before it returns
    const int32_t p[2] = {(int32_t) pos, (int32_t) from};
    cudaMemcpyAsync(x_.pos, p, sizeof p, cudaMemcpyHostToDevice, st_);
}

bool Drafter::draft(int32_t anchor, int64_t pos, int& n, bk::SamplerParams sp, std::string& err) {
    n = std::min(n, kMaxDrafts);
    if (n < 1 || pos <= from_ || pos > end_) {
        n = 0;
        return true;
    }
    const int64_t low = std::max(from_, pos - kDraftWindow);
    // the rows not in the rings yet, and the last one again: its next token is the anchor
    for (int64_t a = std::max(low, std::min(done_, pos - 1)); a < pos;) {
        const int T = (int) std::min<int64_t>(kStep, pos - a);
        int32_t next[kStep];
        for (int t = 0; t < T; ++t) next[t] = a + t + 1 == pos ? anchor : tok_[(a + t + 1) % kDraftCells];
        cudaMemcpyAsync(x_.tok, next, (size_t) T * 4, cudaMemcpyHostToDevice, st_);
        position(a, low);
        if (T <= kRows) {
            if (!run(1, T, [&] { commit(T); }, err)) return false;
        } else {
            commit(T);
        }
        a += T;
    }
    done_ = pos;
    cudaMemcpyAsync(x_.tok, &anchor, 4, cudaMemcpyHostToDevice, st_);
    position(pos, low);
    if (!run(0, 0, [&] { block(); }, err)) return false;
    for (int i = 0; i < n; ++i) {
        if (!run(2, i, [&] { step(i); }, err)) return false;
        bk::sample_tokens(x_.logits, 1, kVocab, nullptr, 0, sp, x_.tok + i + 1, st_);
        draft_chance(x_.scores, w_.slot, x_.tok + i + 1, w_.words, reinterpret_cast<float*>(x_.tok + kRows) + i, st_);
        ++sp.counter;
    }
    if (cudaPeekAtLastError() == cudaSuccess) return true;
    err = "a launch failed";
    return false;
}

// ---- products
void Drafter::one(const Mat& m, const uint16_t* a, float* y, int T, wg::Epilogue e) {
    wg::Call c;
    c.fmt = m.fmt, c.K = m.K, c.n = 1, c.epi = e, c.m[0] = matrix(m, y);
    gemm(c, a, T);
}
void Drafter::two(const Mat& a, float* ya, const Mat& b, float* yb, const uint16_t* act, int T) {
    wg::Call c;
    c.fmt = a.fmt, c.K = a.K, c.n = 2, c.m[0] = matrix(a, ya), c.m[1] = matrix(b, yb);
    gemm(c, act, T);
}
void Drafter::swiglu(const Mat& gate, const Mat& up, const uint16_t* act, uint16_t* out, int T) {
    wg::Call c;
    c.fmt = gate.fmt, c.K = gate.K, c.n = 2, c.epi = wg::Epilogue::SwiGLU, c.act_out = out;
    c.m[0] = matrix(gate, nullptr), c.m[1] = matrix(up, nullptr);
    gemm(c, act, T);
}

// ---- passes: the positions and the tokens are device data, so each replays anywhere
void Drafter::commit(int T) {
    bk::PdlScope pdl(true, true);
    draft_rows_load(rows_, x_.pos, x_.act, T, st_);
    draft_embed(embd_, x_.tok, w_.embd_scale, x_.act2, T, st_);
    one(w_.ctx_rows, x_.act, x_.ctx, T);
    one(w_.ctx_embd, x_.act2, x_.ctx, T, wg::Epilogue::Add);
    wg::norm_pack(x_.ctx, w_.ctx_norm, w_.eps, kDraftWidth, T, x_.act, nullptr, st_);
    for (size_t l = 0; l < w_.layers.size(); ++l) {
        const DraftLayer& L = w_.layers[l];
        two(L.ctx_k, x_.k, L.ctx_v, x_.v, x_.act, T);
        draft_store(x_.k, x_.v, L.k_norm, w_.eps, x_.pos, k_[l], v_[l], T, st_);
    }
}

void Drafter::block() {
    constexpr int T = kBlock;
    cudaMemcpyAsync(x_.h, w_.mask, (size_t) T * kDraftWidth * 4, cudaMemcpyDeviceToDevice, st_);
    bk::PdlScope pdl(true, true);
    draft_embed(embd_, x_.tok, w_.embd_scale, x_.act, 1, st_);
    one(w_.ctx_embd, x_.act, x_.h, 1, wg::Epilogue::Add);
    for (size_t l = 0; l < w_.layers.size(); ++l) {
        const DraftLayer& L = w_.layers[l];
        wg::norm_pack(x_.h, L.attn_norm, w_.eps, kDraftWidth, T, x_.act, nullptr, st_);
        one(L.q, x_.act, x_.q, T);
        two(L.k, x_.k, L.v, x_.v, x_.act, T);
        draft_store(x_.k, x_.v, L.k_norm, w_.eps, x_.pos, k_[l], v_[l], T, st_);
        draft_attend(x_.q, L.q_norm, w_.eps, x_.pos, k_[l], v_[l], x_.act, T, st_);
        one(L.o, x_.act, x_.h, T, wg::Epilogue::Add);
        wg::norm_pack(x_.h, L.ffn_norm, w_.eps, kDraftWidth, T, x_.act, nullptr, st_);
        swiglu(L.gate, L.up, x_.act, x_.act2, T);
        one(L.down, x_.act2, x_.h, T, wg::Epilogue::Add);
    }
}

// Draft i + 1 from block row i and token i (0: the anchor): h += down(swiglu(norm(h + embedding))), then the head.
void Drafter::step(int i) {
    float* h = x_.h + (size_t) i * kDraftWidth;
    bk::PdlScope pdl(true, true);
    draft_embed(embd_, x_.tok + i, w_.embd_scale, x_.act, 1, st_);
    one(w_.step_embd, x_.act, x_.step, 1);
    bk::add_scaled(x_.step, h, nullptr, kDraftWidth, st_);
    wg::norm_pack(x_.step, w_.step_norm, w_.eps, kDraftWidth, 1, x_.act, nullptr, st_);
    swiglu(w_.step_gate, w_.step_up, x_.act, x_.act2, 1);
    one(w_.step_down, x_.act2, h, 1, wg::Epilogue::Add);
    wg::norm_pack(h, w_.out_norm, w_.eps, kDraftWidth, 1, x_.act, nullptr, st_);
    one(w_.out, x_.act, x_.y, 1);
    wg::pack(x_.y, kEmbd, kEmbd, 1, x_.act2, st_);
    one(w_.head, x_.act2, x_.scores, 1);
    draft_scatter(x_.scores, w_.slot, x_.logits, st_);
}

}  // namespace basalt::models::dory2
