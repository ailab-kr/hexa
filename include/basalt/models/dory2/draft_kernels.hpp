// include/basalt/models/dory2/draft_kernels.hpp - the block drafter's steps between its matrix products. Positions are read
// from the device: pos[0] the first row's, pos[1] (attention) the first context row's.
#pragma once

#include "basalt/models/dory2/kernels.hpp"

namespace basalt::models::dory2 {

constexpr int kDraftWidth = 1024, kDraftHead = 64;   ///< the drafter's row and head widths
constexpr int kDraftWindow = 1024;                   ///< the context rows a block sees
constexpr int kDraftCells = kDraftWindow + 16;       ///< the rings' cells: a block's and a window's rows never meet the oldest seen

/// The target's head rows (bf16) into the ring at pos .. , and back out of it in order.
void draft_rows_store(const uint16_t* act, const int32_t* pos, uint16_t* ring, int T, cudaStream_t st);
void draft_rows_load(const uint16_t* ring, const int32_t* pos, uint16_t* act, int T, cudaStream_t st);
/// act = bf16(the tokens' embedding rows * scale)
void draft_embed(const uint16_t* embd, const int32_t* tok, float scale, uint16_t* act, int T, cudaStream_t st);
/// Keys (each head normed with weight w, then turned by its position) and values into a layer's fp16 ring.
void draft_store(const float* k, const float* v, const float* w, float eps, const int32_t* pos, uint16_t* kc, uint16_t* vc, int T, cudaStream_t st);
/// A block's T queries over the context rows pos[1] .. pos[0] - 1 and the block's own, as bf16 rows.
void draft_attend(const float* q, const float* w, float eps, const int32_t* pos, const uint16_t* kc, const uint16_t* vc, uint16_t* act, int T, cudaStream_t st);
/// The drafter's scores in the whole vocabulary: `slot` a token's row in its head, -1 for none (never picked).
void draft_scatter(const float* y, const int32_t* slot, float* logits, cudaStream_t st);
/// out = the softmax over the drafter's n scores at the token *tok.
void draft_chance(const float* y, const int32_t* slot, const int32_t* tok, int n, float* out, cudaStream_t st);

}  // namespace basalt::models::dory2
