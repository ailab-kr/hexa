// src/models/dory2/session.cpp - a Dory 2 conversation: its caches, the windows and prompt chunks over them, its drafts.
//
// The recurrent state after p tokens lies in slot p % kStates, so a window leaves the state of each of its rows and the
// next one may start at any of them. lo_ .. hi_ are the positions whose states are there.
#include "models/dory2/drafter.hpp"
#include "models/dory2/model.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/expert_spill.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::dory2 {
namespace {

namespace bk = basalt::kernels;

struct Cache {   // one layer in one loop
    float *state = nullptr, *ring = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
    bk::KvInt8 q8;
};

class Session final : public model::ModelSession {
public:
    explicit Session(Dory2Model& m) : m_(m), g_(m.geo()), st_(m.stream()), x_(m.scratch()) {}
    ~Session() override {
        cudaStreamSynchronize(st_);
        graphs_.clear();
        for (void* p : own_) cudaFree(p);
        if (pick_h_) cudaFreeHost(pick_h_);
    }

    bool init(std::string& err) {
        bool ok = true;
        const auto cache = [&](int l) {
            Cache c;
            const size_t n = (size_t) m_.context() * kKvHeads * kHeadDim;
            if (g_.pattern[(size_t) l] == 'M') {
                c.state = (float*) core::device_take(own_, kStates * kStateFloats * 4, ok);
                c.ring = (float*) core::device_take(own_, (size_t) kRing * kConvChannels * 4, ok);
                if (ok) recurrent_.push_back(c);
            } else if (g_.pattern[(size_t) l] == '*') {
                if (m_.int8()) {
                    c.q8.k = (int8_t*) core::device_take(own_, n, ok), c.q8.v = (int8_t*) core::device_take(own_, n, ok);
                    c.q8.ks = (uint16_t*) core::device_take(own_, n / 32, ok), c.q8.vs = (uint16_t*) core::device_take(own_, n / 32, ok);
                } else {
                    c.kc = (uint16_t*) core::device_take(own_, n * 2, ok), c.vc = (uint16_t*) core::device_take(own_, n * 2, ok);
                }
                if (ok) cells_.push_back(c);
            }
            return c;
        };
        for (int l = 0; l < g_.n_in; ++l) in_.push_back(cache(l));
        for (int k = 0; k < m_.loops(); ++k)
            for (int l = 0; l < g_.n_loop; ++l) loop_.push_back(cache(g_.n_in + l));
        for (int l = 0; l < g_.n_out; ++l) out_.push_back(cache(g_.n_in + g_.n_loop + l));
        logits_ = (float*) core::device_take(own_, (size_t) kRows * kVocab * 4, ok);
        lp_ = (float*) core::device_take(own_, (bk::row_logprobs_scratch_floats(kRows, kVocab) + (size_t) kRows * bk::kLogprobStride) * 4, ok);
        pick_ = (int32_t*) core::device_take(own_, 4 * kRows, ok);
        void* h = nullptr;
        ok = ok && cudaMallocHost(&h, 3 * kRows * 4) == cudaSuccess;
        pick_h_ = (int32_t*) h;
        if (!ok) {
            err = "out of device memory for a conversation";
            return false;
        }
        draws_.init(kVocab, [this](size_t bytes) {
            bool ok = true;
            return core::device_take(own_, bytes, ok);
        });
        std::fill(chance_, chance_ + kRows, 0.9f);
        if (m_.drafter()) {
            block_ = std::make_unique<Drafter>(*m_.drafter(), m_.embd(), m_.draft_scratch(), st_);
            if (!block_->init([this](size_t bytes) {
                    bool got = true;
                    return core::device_take(own_, bytes, got);
                })) {
                err = "out of device memory for a conversation's drafter";
                return false;
            }
        }
        return true;
    }

    int max_window() const override { return std::max(1, m_.spec()); }
    int max_lookup_window() const override { return m_.spec() >= 2 ? kRows : 1; }
    bool copy_drafts() const override { return m_.spec() >= 2; }
    int max_verify_window() const override { return kRows; }
    // a long message with another ending goes on from a checkpoint near its end: a cut read gives the same bits
    int64_t prompt_checkpoint_rows() const override { return 1024; }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (model::Result e = enter(r.pos, r.n_tokens); !e.ok()) return e;
        head_rows_ = 0;
        for (int t0 = 0; t0 < r.n_tokens;) {
            const int T = std::min(kChunk, r.n_tokens - t0);
            const int64_t pos = r.pos + t0;
            tokens(r.tokens + t0, 0, T);
            position(pos);
            x_.hin_of = nullptr;
            if (!run(Part::Input, 0, T, false) || !run(Part::Target, 0, T, false) || cudaStreamSynchronize(st_) != cudaSuccess) return broken("the prompt failed");
            lo_ = hi_ = pos + T;
            if (block_) block_->note(r.tokens + t0, pos, T);
            t0 += T;
            if (r.progress) r.progress(t0);
            if (t0 < r.n_tokens && r.stop && r.stop()) break;
        }
        return {};
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens < 1) return {model::Status::Error, "dory2: an empty window"};
        if (model::Result e = enter(r.pos, r.n_tokens); !e.ok()) return e;
        for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
            const int T = std::min(kRows, r.n_tokens - t0);
            const int64_t pos = r.pos + t0;
            const bool last = t0 + T == r.n_tokens, want = r.row_tokens || (last && (r.next_token || r.logits));
            const int32_t* tok = r.tokens + t0;
            int have = 0;   // rows of the input block the drafts already ran
            if (x_.hin_of == this && in_pos_ == pos)
                while (have < std::min(in_n_, T) && in_tok_[have] == tok[have]) ++have;
            tokens(tok, 0, T);
            if (have < T) {
                position(pos + have);
                if (!run(Part::Input, have, T - have, true)) return broken("the window failed");
            }
            position(pos);
            if (!run(Part::Target, 0, T, true)) return broken("the window failed");
            x_.hin_of = nullptr;
            lo_ = std::max(lo_, pos + T - kRows), hi_ = pos + T;
            if (block_) block_->note(tok, pos, T);
            head_rows_ = T;
            if (want) {
                std::string err;
                if (!draw(r, t0, T, pos, err)) return broken(err);
                if (core::window_sync::host_sync(st_) != cudaSuccess) return broken("the pick failed");
                if (r.row_tokens) std::copy(pick_h_, pick_h_ + T, r.row_tokens + t0);
                if (last && r.next_token) *r.next_token = pick_h_[T - 1];
                if (last && r.logits)
                    if (model::Result c = copy_logits(T - 1, r.logits); !c.ok()) return c;
            }
        }
        return {};
    }

    // ---- drafts: one loop over the caches of the target's last loop, a token at a time
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        n = std::min(n, kRows - 1);
        if (model::Result e = enter(pos, n + 1); !e.ok()) return e;
        if (offered_ > 0 && pos > draft_pos_) {   // how the last drafts did: the next ones' chances
            const int kept = (int) std::min<int64_t>(pos - draft_pos_ - 1, offered_);
            for (int i = 0; i < std::min(kept + 1, offered_); ++i) chance_[i] += 0.05f * ((i < kept ? 1.0f : 0.0f) - chance_[i]);
        }
        draft_pos_ = pos, offered_ = n;
        if (!block_) tokens(&anchor, 0, 1);
        bk::SamplerParams sp = sampling_;
        sp.counter += (uint64_t) std::max<int64_t>(0, pos - sampled_pos_);
        sp.logit_bias = draws_.bias();
        if (block_) {
            std::string err;
            if (!block_->draft(anchor, pos, n, sp, err)) return broken("a draft failed: " + err);
            offered_ = n;
            if (n > 0 && cudaMemcpyAsync(pick_h_ + kRows, block_->tokens(), 2 * kRows * 4, cudaMemcpyDeviceToHost, st_) != cudaSuccess) return broken("a draft failed");
            return {};
        }
        for (int i = 0; i < n; ++i) {
            position(pos + i);
            if (!run(Part::Input, i, 1, true) || !run(Part::Draft, i, 1, true)) return broken("a draft failed");
            bk::sample_tokens(x_.dlogits, 1, kVocab, nullptr, 0, sp, x_.tok + i + 1, st_);
            ++sp.counter;
        }
        if (cudaMemcpyAsync(pick_h_ + kRows, x_.tok, (size_t) (n + 1) * 4, cudaMemcpyDeviceToHost, st_) != cudaSuccess) return broken("a draft failed");
        // the drafts' rows stand in the caches past `pos`, and over the oldest states
        hi_ = pos, lo_ = std::max(lo_, pos + n - kRows);
        x_.hin_of = this, in_pos_ = pos, in_n_ = 0;
        return {};
    }
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        if (core::window_sync::host_sync(st_) != cudaSuccess) return broken("a draft failed");
        const int32_t* t = pick_h_ + kRows;
        std::copy(t, t + offered_, in_tok_);   // the last draft's own input row did not run
        in_n_ = block_ ? 0 : offered_;
        n = offered_ = std::min(offered_, max_n);
        for (int i = 0; i < n; ++i) ids[i] = t[i + 1], conf[i] = chance_[i];
        if (block_ && n > 0) std::memcpy(conf, t + kRows, (size_t) n * 4);
        return {};
    }

    // ---- requests on the last window's rows
    model::Result set_logit_bias(const float* bias) override {
        std::string e;
        return draws_.set_bias(bias, st_, e) ? model::Result{} : broken(e);
    }
    model::Result resample_row(int row, const uint32_t* allow, const float* bias, int32_t& token) override {
        std::string e;
        if (row < 0 || row >= head_rows_) return {model::Status::Error, "dory2: the row is not in the last window"};
        return draws_.redraw(rows(), row, sampling_, allow, bias, false, pick_, &token, e) ? model::Result{} : broken(e);
    }
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "dory2: the session keeps the last window's logits only"};
        float* d = lp_ + bk::row_logprobs_scratch_floats(kRows, kVocab);
        return draws_.logprobs(rows(), row0, n, picks, top, lp_, d, pick_, out) == core::HeadDraws::Logprobs::ok ? model::Result{}
                                                                                                                  : broken("the log probabilities failed");
    }
    model::Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= head_rows_) return {model::Status::Error, "dory2: no logits for that row"};
        cudaStreamSynchronize(st_);
        return core::device_copy(out, logits_ + (size_t) row * kVocab, (size_t) kVocab * 4, cudaMemcpyDeviceToHost) == cudaSuccess
                   ? model::Result{} : broken("copying the logits failed");
    }

    // ---- checkpoints: every delta product's state and the convolution rows before `pos`
    size_t running_bytes() const override { return recurrent_.size() * (kStateFloats + (kConvTaps - 1) * kConvChannels) * 4; }
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        if (save && (pos < lo_ || pos > hi_)) return {model::Status::Error, "dory2: the state has moved past the checkpoint"};
        s.regions.clear();
        for (const Cache& c : recurrent_) {
            s.regions.push_back({(uint8_t*) (c.state + (size_t) (pos & (kStates - 1)) * kStateFloats), kStateFloats * 4});
            for (int r = kConvTaps - 1; r > 0; --r)
                s.regions.push_back({(uint8_t*) (c.ring + (size_t) ((pos - r) & (kRing - 1)) * kConvChannels), (size_t) kConvChannels * 4});
        }
        s.stream = st_;
        return {};
    }
    model::Result running_restored(int64_t pos, const uint8_t*) override {
        lo_ = hi_ = pos, offered_ = 0;
        if (block_) block_->restart(pos);
        return {};
    }

    // ---- the attention cells of a parked conversation
    size_t cells_bytes(int64_t n) const override {
        const size_t v = (size_t) n * kKvHeads * kHeadDim;
        return cells_.size() * 2 * (m_.int8() ? v + v / 32 : v * 2);
    }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions < 0 || positions > m_.context()) return {model::Status::Error, "dory2: positions past the context"};
        cudaStreamSynchronize(st_);
        kv.clear();
        for (const Cache& c : cells_) {
            core::ConversationKv k = shape(positions);
            if (!each(c, k, positions, true)) return broken("reading a cache back failed");
            kv.push_back(std::move(k));
        }
        return {};
    }
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions < 0 || positions > m_.context() || kv.size() != cells_.size()) return {model::Status::Error, "dory2: a parked conversation has other caches"};
        cudaStreamSynchronize(st_);
        for (size_t i = 0; i < kv.size(); ++i) {
            const core::ConversationKv want = shape(positions);
            if (kv[i].format != want.format || kv[i].cells != positions || kv[i].heads != want.heads || kv[i].head_dim != want.head_dim)
                return {model::Status::Error, "dory2: a parked conversation has other caches"};
            if (!each(cells_[i], const_cast<core::ConversationKv&>(kv[i]), positions, false)) return broken("writing a cache back failed");
        }
        return {};
    }

    std::string info_words() const override {
        return std::string("kv=") + (m_.int8() ? "int8" : "fp16") + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes()) +
               " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.host_bytes()) + " " + program::spill_words({});
    }
    // every weight stays on the card: nothing to lend, SLEEP goes on to the driver
    model::Result set_low_memory(bool, int64_t&) override { return cudaStreamSynchronize(st_) == cudaSuccess ? model::Result{} : broken("the stream failed"); }

private:
    enum class Part : int { Input, Target, Draft };

    model::Result broken(const std::string& what) {
        lo_ = 1, hi_ = 0, offered_ = 0;   // no state left to go on from
        if (block_) block_->restart(0);
        return {model::Status::Error, "dory2: " + what};
    }

    // A read or window may start at a position whose state is here; position 0 starts a conversation.
    model::Result enter(int64_t pos, int n) {
        if (pos + n > m_.context()) return {model::Status::Refused, "dory2: the request runs past the context"};
        if (pos == 0) {
            for (const Cache& c : recurrent_) {   // the state after 0 tokens, and the convolution's rows before the first
                cudaMemsetAsync(c.state, 0, kStateFloats * 4, st_);
                cudaMemsetAsync(c.ring, 0, (size_t) kRing * kConvChannels * 4, st_);
            }
            lo_ = hi_ = 0, offered_ = 0;
        } else if (pos < lo_ || pos > hi_) {
            return {model::Status::Error, "dory2: no state at position " + std::to_string(pos)};
        }
        return {};
    }

    void tokens(const int32_t* t, int at, int n) {   // the runtime reads small host copies before it returns
        cudaMemcpyAsync(x_.tok + at, t, (size_t) n * 4, cudaMemcpyHostToDevice, st_);
    }
    void position(int64_t pos) {
        const int32_t p = (int32_t) pos;
        cudaMemcpyAsync(x_.pos, &p, 4, cudaMemcpyHostToDevice, st_);
    }

    // ---- products
    static wg::Matrix matrix(const Mat& m, float* y, int64_t ld, const float* rs = nullptr) {
        wg::Matrix w;
        w.w = m.w, w.rows = m.rows, w.scale = m.scale, w.y = y, w.ld_y = ld, w.row_scales = rs ? rs : m.rs;
        return w;
    }
    // FP8 products take a group of rows a call, the others a chunk's
    void gemm(wg::Call& c, const uint16_t* a, int T) {
        const int step = c.fmt == wg::Format::F8 ? wg::kRows : T;
        for (int t = 0; t < T; t += step) {
            wg::gemm(c, a + (size_t) t * c.K, std::min(step, T - t), x_.ws, st_);
            for (int i = 0; i < c.n; ++i) c.m[i].y += (size_t) step * c.m[i].ld_y;
        }
    }
    void one(const Mat& m, const uint16_t* a, float* y, int T, wg::Epilogue e = wg::Epilogue::Store, const float* rs = nullptr) {
        wg::Call c;
        c.fmt = m.fmt, c.K = m.K, c.n = 1, c.epi = e, c.m[0] = matrix(m, y, m.rows, rs);
        gemm(c, a, T);
    }
    struct Out { const Mat* m; float* y; int64_t ld; };
    void many(std::initializer_list<Out> os, const uint16_t* a, int T) {   // one input's matrices, in as few launches as their formats allow
        for (const wg::Format f : {wg::Format::Nvfp4, wg::Format::F8, wg::Format::Bf16}) {
            wg::Call c;
            c.fmt = f, c.n = 0;
            for (const Out& o : os) {
                if (o.m->fmt != f) continue;
                c.K = o.m->K, c.m[c.n++] = matrix(*o.m, o.y, o.ld);
                if (c.n == wg::kMaxMatrices) gemm(c, a, T), c.n = 0;
            }
            if (c.n) gemm(c, a, T);
        }
    }

    // ---- one layer: x += gate * f(norm(x)), a looped layer's normed rows under its loop's conditions and adapter
    void layer(int l, const Cache& in, const Cond* c, float* x, int T, bool keep) {
        const Layer& w = m_.layer(l);
        if (!c) {
            norm(x, w.norm, nullptr, nullptr, nullptr, x_.act, T, st_);
        } else {
            norm(x, w.norm, c->g, c->b, x_.xn, x_.act, T, st_);
            one(w.ad, x_.act, x_.y, T, wg::Epilogue::Store, c->ad_rs);
            wg::pack(x_.y, kAdapter, kAdapter, T, x_.act2, st_);
            one(w.au, x_.act2, x_.y2, T);
            add_pack(x_.xn, x_.y2, x_.act, T, st_);
        }
        if (w.kind == '-') {
            one(w.up, x_.act, x_.up, T);
            relu2_pack(x_.up, x_.act2, T, st_);
        } else if (w.kind == 'M') {
            constexpr int kK0 = 3 * kEmbd, kQ0 = kK0 + 3 * kKeyHeads * kKeyDim;
            many({{&w.v, x_.raw, kConvChannels}, {&w.k, x_.raw + kK0, kConvChannels}, {&w.q, x_.raw + kQ0, kConvChannels},
                  {&w.z, x_.gate, kEmbd}, {&w.coef, x_.coef, kCoefs}}, x_.act, T);
            delta({x_.raw, x_.gate, x_.coef, w.conv, w.dt, w.a, w.gamma, x_.pos, in.state, in.ring, x_.act2}, T, keep, st_);
        } else {
            many({{&w.q, x_.up, kEmbd}, {&w.k, x_.raw, kKvHeads * kHeadDim}, {&w.v, x_.gate, kKvHeads * kHeadDim}}, x_.act, T);
            kv_store(x_.raw, x_.gate, x_.pos, in.kc, in.vc, in.q8, T, st_);
            bk::GqaWindowSeg s;
            s.k_cache = in.kc, s.v_cache = in.vc, s.q8 = in.q8, s.T = T, s.hi = T, s.window = s.cap = m_.context(), s.pos_dev = x_.pos, s.causal = true;
            bk::gqa_window_attn_segs(x_.up, kHeads, kKvHeads, kHeadDim, &s, 1, x_.attn_scr, m_.context(), x_.attn, st_, false, x_.act2);
        }
        if (!c) one(w.o, x_.act2, x, T, wg::Epilogue::Add);
        else if (c->o_rs) one(w.o, x_.act2, x, T, wg::Epilogue::Add, c->o_rs);
        else one(w.o, x_.act2, x_.y, T), add_gated(x, x_.y, c->gate, T, st_);
    }

    // The input block leaves its rows in hin; the others run K loops and the output block over them, the rows in s.
    void body(Part part, int at, int T, bool keep) {
        bk::PdlScope pdl(true, true);
        float* h = x_.hin + (size_t) at * kEmbd;
        if (part == Part::Input) {
            embed(m_.embd(), x_.tok + at, h, T, st_);
            for (int l = 0; l < g_.n_in; ++l) layer(l, in_[(size_t) l], nullptr, h, T, keep);
            return;
        }
        const int K = part == Part::Target ? m_.loops() : 1, last = m_.loops() - 1;
        cudaMemcpyAsync(x_.s, h, (size_t) T * kEmbd * 4, cudaMemcpyDeviceToDevice, st_);
        bk::PdlScope after_copy(true, true);
        for (int k = 0; k < K; ++k) {
            const Seam& e = m_.seam(K, k);
            loop_in(x_.s, h, x_.li, x_.act2, k == 0 ? x_.x : nullptr, T, st_);
            if (k > 0) norm(x_.li, m_.loop_norm, e.g, e.b, x_.x, nullptr, T, st_), mix_in(x_.x, h, e.mix, T, st_);
            one(m_.loop_p(), x_.act2, x_.p, T);
            const int caches = part == Part::Target ? k : last;   // a draft works on the target's last loop
            for (int l = 0; l < g_.n_loop; ++l)
                layer(g_.n_in + l, loop_[(size_t) (caches * g_.n_loop + l)], &m_.cond(K, k, g_.n_in + l), x_.x, T, keep);
            loop_out(x_.s, x_.x, x_.p, m_.pb, m_.alpha, e.exit, T, st_);
        }
        for (int l = 0; l < g_.n_out; ++l) {
            const int at_l = g_.n_in + g_.n_loop + l;
            layer(at_l, out_[(size_t) l], &m_.cond(K, K - 1, at_l), x_.s, T, keep);
        }
        const bool rows = block_ && part == Part::Target;
        if (!keep && !rows) return;   // a prompt's rows ask for no head
        norm(x_.s, m_.out_norm, nullptr, nullptr, nullptr, x_.act, T, st_);
        if (rows) block_->keep_rows(x_.act, x_.pos, T);
        if (!keep) return;
        one(m_.head(), x_.act, part == Part::Target ? logits_ : x_.dlogits, T);
    }

    bool run(Part part, int at, int T, bool keep) {
        if (!keep && T != kChunk) {   // a prompt's last chunk may have any length
            body(part, at, T, keep);
            return cudaPeekAtLastError() == cudaSuccess;
        }
        core::CapturedGraph& g = graphs_[{(int) part, at, T, keep}];
        std::string err;
        if (!g.valid()) {
            if (!g.begin(st_, err)) return false;
            body(part, at, T, keep);
            if (!g.end(st_, err)) return false;
        }
        return g.launch(st_, err);
    }

    bool draw(const model::DecodeRequest& r, int t0, int T, int64_t pos, std::string& err) {
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else sp.greedy = true, sp.temperature = 0.f;
        sp.counter += (uint64_t) t0;
        sp.logit_bias = draws_.bias();
        history_len_ = r.history ? r.history_len : 0;
        if (history_len_ > 0) {
            const size_t n = (size_t) kRows * history_len_;
            if (d_hist_len_ < n) {
                bool ok = true;
                d_hist_ = (int32_t*) core::device_take(own_, n * 4, ok);
                if (!ok) {
                    err = "out of device memory for the sampling history";
                    return false;
                }
                d_hist_len_ = n;
            }
            cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) T * history_len_ * 4, cudaMemcpyHostToDevice, st_);
        }
        sampling_ = sp, sampled_pos_ = pos;
        bk::sample_tokens(logits_, T, kVocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st_);
        if (cudaMemcpyAsync(pick_h_, pick_, (size_t) T * 4, cudaMemcpyDeviceToHost, st_) == cudaSuccess) return true;
        err = "the pick failed";
        return false;
    }
    core::HeadRows rows() const {
        core::HeadRows h;
        h.logits = logits_, h.stream = st_, h.history = history_len_ > 0 ? d_hist_ : nullptr, h.history_len = history_len_;
        return h;
    }

    core::ConversationKv shape(int64_t positions) const {
        core::ConversationKv k;
        k.format = m_.int8() ? 4 : 3, k.page_size = 1, k.cells = positions, k.heads = kKvHeads, k.head_dim = kHeadDim;
        return k;
    }
    // a cache's first cells to the parked buffers or back; an int8 cell's scales follow its codes in k and v
    bool each(const Cache& c, core::ConversationKv& kv, int64_t positions, bool save) {
        const size_t n = (size_t) positions * kKvHeads * kHeadDim;
        const auto copy = [&](void* dev, core::ConversationBuffer& to, size_t bytes) {
            if (save) to.resize_for_overwrite(bytes);
            else if (to.size() < bytes) return false;
            return to.visit(0, bytes, [&](uint8_t* p, size_t m, size_t at) {
                uint8_t* d = static_cast<uint8_t*>(dev) + at;
                return (save ? cudaMemcpy(p, d, m, cudaMemcpyDeviceToHost) : core::device_copy(d, p, m, cudaMemcpyHostToDevice)) == cudaSuccess;
            });
        };
        if (!m_.int8()) return copy(c.kc, kv.k, n * 2) && copy(c.vc, kv.v, n * 2);
        return copy(c.q8.k, kv.k, n) && copy(c.q8.v, kv.v, n) && copy(c.q8.ks, kv.k_scale, n / 32) && copy(c.q8.vs, kv.v_scale, n / 32);
    }

    Dory2Model& m_;
    const Geometry& g_;
    cudaStream_t st_;
    Scratch& x_;
    std::vector<void*> own_;
    std::vector<Cache> in_, loop_, out_, recurrent_, cells_;
    std::map<std::tuple<int, int, int, bool>, core::CapturedGraph> graphs_;
    std::unique_ptr<Drafter> block_;   // the pack's block drafter
    core::HeadDraws draws_;
    float *logits_ = nullptr, *lp_ = nullptr;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0, head_rows_ = 0;
    bk::SamplerParams sampling_;       // the last window's draw, and the position of its first row
    int64_t sampled_pos_ = 0;
    int64_t lo_ = 0, hi_ = 0;
    int64_t draft_pos_ = 0, in_pos_ = 0;
    int offered_ = 0, in_n_ = 0;
    int32_t in_tok_[kRows] = {};       // the tokens whose input rows the drafts left in hin
    float chance_[kRows] = {};
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(Dory2Model& m, std::string& err) {
    auto s = std::make_unique<Session>(m);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::dory2
