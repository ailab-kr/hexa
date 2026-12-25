// src/models/dory2/drafter.hpp - Dory 2's block drafter (the pack's `draft` section, tools/convert/dory2_draft_attach.py).
//
// It reads the target's own last rows: the ones the head reads, a position each. A context row is the target's row at p with
// the token at p + 1, projected and normed; each layer keys and values it into a ring by position. A block is `kBlock` rows
// after the anchor: learned mask rows, the first with the anchor's embedding, through four layers of attention (over the
// last kDraftWindow context rows and the block itself) and a SwiGLU. The drafts are then drawn in order, each from its block
// row and the draft before it (a small step network) by the drafter's head: the target's head rows of the words its replies
// use. The target checks every draft, so the drafter changes the speed only.
#pragma once

#include "basalt/core/graph.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/dory2/draft_kernels.hpp"
#include "models/dory2/model.hpp"

#include <functional>

namespace basalt::models::dory2 {

constexpr int kBlock = 7;             ///< a block's rows
constexpr int kMaxDrafts = kRows - 1; ///< a window holds the anchor and these

struct DraftLayer {
    Mat q, k, v, ctx_k, ctx_v, o, gate, up, down;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};
struct DraftWeights {
    int words = 0;
    float embd_scale = 1.0f, eps = 0.0f;
    std::vector<DraftLayer> layers;
    Mat ctx_rows, ctx_embd, out, head, step_embd, step_gate, step_up, step_down;
    const float *ctx_norm = nullptr, *out_norm = nullptr, *step_norm = nullptr, *mask = nullptr;
    const int32_t* slot = nullptr;    ///< [kVocab] a token's row in the head, -1 for none
};

/// What the sessions share: one drafts at a time.
struct DraftScratch {
    float *ctx = nullptr, *k = nullptr, *v = nullptr, *q = nullptr, *h = nullptr, *y = nullptr, *step = nullptr, *scores = nullptr, *logits = nullptr;
    uint16_t *act = nullptr, *act2 = nullptr;
    int32_t *tok = nullptr, *pos = nullptr;
    wg::Workspace ws;
};
/// Every product's scratch need, and the buffers through `device` (null: out of memory).
bool lay_draft(const DraftWeights& w, DraftScratch& s, const std::function<void*(size_t)>& device);
uint64_t draft_session_bytes(const DraftWeights& w);

/// A session's drafter: the target's rows by position, the layers' rings, what they hold.
class Drafter {
public:
    Drafter(const DraftWeights& w, const uint16_t* embd, DraftScratch& s, cudaStream_t st) : w_(w), embd_(embd), x_(s), st_(st) {}
    bool init(const std::function<void*(size_t)>& device);

    /// In the target's own pass, after its last norm: rows of `act` at *pos .. into the ring (kernels only: capturable).
    void keep_rows(const uint16_t* act, const int32_t* pos, int T) const { draft_rows_store(act, pos, rows_, T, st_); }
    /// Those rows' tokens, on the host.
    void note(const int32_t* tokens, int64_t pos, int T);
    /// The rows end at `pos`: what is known past a conversation's start, a checkpoint or a failure is nothing.
    void restart(int64_t pos) { from_ = done_ = end_ = pos; }

    /// n drafts after `anchor` at pos, drawn as `sp` draws the rows from pos on; the tokens (the anchor first) in x_.tok.
    /// `n` is 0 when no row is known.
    bool draft(int32_t anchor, int64_t pos, int& n, kernels::SamplerParams sp, std::string& err);
    /// The anchor and the drafts, then (from kRows on) each draft's stated chance as fp32: 2 kRows values on the card.
    const int32_t* tokens() const { return x_.tok; }

private:
    bool run(int kind, int n, const std::function<void()>& body, std::string& err);
    void position(int64_t pos, int64_t from);
    void commit(int T);
    void block();
    void step(int i);
    void gemm(wg::Call& c, const uint16_t* a, int T) { wg::gemm(c, a, T, x_.ws, st_); }
    void one(const Mat& m, const uint16_t* a, float* y, int T, wg::Epilogue e = wg::Epilogue::Store);
    void two(const Mat& a, float* ya, const Mat& b, float* yb, const uint16_t* act, int T);
    void swiglu(const Mat& gate, const Mat& up, const uint16_t* act, uint16_t* out, int T);

    const DraftWeights& w_;
    const uint16_t* embd_;
    DraftScratch& x_;
    cudaStream_t st_;
    uint16_t* rows_ = nullptr;
    std::vector<uint16_t*> k_, v_;
    int32_t tok_[kDraftCells] = {};
    int64_t from_ = 0, done_ = 0, end_ = 0;   ///< rows from_ .. end_ - 1 are kept, those below done_ are in the rings
    std::map<std::pair<int, int>, core::CapturedGraph> graphs_;
};

}  // namespace basalt::models::dory2
