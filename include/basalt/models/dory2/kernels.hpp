// include/basalt/models/dory2/kernels.hpp - the steps of a Dory 2 layer between its matrix products. Rows are tokens,
// row-major, fp32 unless said otherwise; the activations of the next product are bf16 rows. A window's first position is
// read from the device (`pos`), so a captured window replays at any position.
#pragma once

#include "basalt/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::dory2 {

constexpr int kEmbd = 3072, kFf = 12288, kVocab = 131072;
constexpr int kKeyHeads = 8, kValueHeads = 96;        ///< the delta product's heads: twelve value heads share a key head
constexpr int kKeyDim = 64, kValueDim = 32;
constexpr int kConvChannels = 11264;                  ///< what its convolution reads: v (3 x 3072), k (3 x 512), q (512)
constexpr int kConvTaps = 4;
constexpr int kCoefs = 384;                           ///< its decay (96) and three gates (3 x 96)
constexpr int kKvHeads = 8, kHeads = 24, kHeadDim = 128;   ///< the attention layers
constexpr int kAdapter = 256;                         ///< the loop adapter's rank
constexpr int kRing = 16;                             ///< rows of convolution inputs kept, by position (a power of two)
constexpr int kStates = 8;                            ///< recurrent states kept, by position (a power of two)
constexpr size_t kStateFloats = (size_t) kValueHeads * kKeyDim * kValueDim;
constexpr float kEps = 1e-5f;

/// One delta-product layer: the state after p tokens lives in slot p % kStates of `state`, the convolution's inputs of
/// token p in row p % kRing of `ring`.
struct DeltaArgs {
    const float *raw, *gate, *coef;      ///< the window's products: [T][kConvChannels], [T][kEmbd], [T][kCoefs]
    const float *conv, *dt, *a, *gamma;  ///< [kConvChannels][kConvTaps], [96], [96], [kEmbd]
    const int32_t* pos;
    float *state, *ring;
    uint16_t* act;
};

/// x = the tokens' embedding rows (bf16, on the card or page-locked in host memory).
void embed(const uint16_t* embd, const int32_t* tok, float* x, int T, cudaStream_t st);
/// The RMS norm of each row times w, then times g plus b (null: neither), as fp32 (xn, may be null) and bf16 (act, may be null).
void norm(const float* x, const float* w, const float* g, const float* b, float* xn, uint16_t* act, int T, cudaStream_t st);
/// act = bf16(x + y)
void add_pack(const float* x, const float* y, uint16_t* act, int T, cudaStream_t st);
/// x += y * gate
void add_gated(float* x, const float* y, const float* gate, int T, cudaStream_t st);
/// act = bf16(max(y, 0)^2), rows of kFf
void relu2_pack(const float* y, uint16_t* act, int T, cudaStream_t st);
/// The delta product over T rows in order. `keep`: every row's state stays (T < kStates), so a window can be cut back;
/// else only the last row's.
void delta(const DeltaArgs& a, int T, bool keep, cudaStream_t st);
/// k and v rows into cells *pos + t: the int8 cache when q8.k is set, else the fp16 one.
void kv_store(const float* k, const float* v, const int32_t* pos, uint16_t* kc, uint16_t* vc, const kernels::KvInt8& q8, int T, cudaStream_t st);
/// A loop's entry: li = s + h, its bf16 rows in act, and x = li when x is given.
void loop_in(const float* s, const float* h, float* li, uint16_t* act, float* x, int T, cudaStream_t st);
/// x += h * mix
void mix_in(float* x, const float* h, const float* mix, int T, cudaStream_t st);
/// A loop's end: s += sigmoid(p + pb) * alpha * exit * (x - s)
void loop_out(float* s, const float* x, const float* p, const float* pb, const float* alpha, const float* exit, int T, cudaStream_t st);

}  // namespace basalt::models::dory2
