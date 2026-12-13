// include/basalt/kernels/i8p.cuh - the bit-plane layout of the int8 head (the pack's head_i8 rows: 2048 int8 codes a
// row, then one FP32 scale a row after all the codes), as every kernel that reads the head takes it.
//
// A row keeps its 2048 bytes, in tiles of 128 values that keep their 128 bytes (so a [rows][128] tile of the int8 rows and
// of the planes are the same bytes of a row): for every code u = q + 128 of the tile its bits 4..7 (a nibble plane, 16
// bytes a block of 32 values), then its bits 2..3 and then its bits 0..1 (two 2-bit planes, 8 bytes a block), each block
// in q80p's arrangement (q80p.cuh).  A screen reads the first 64 or 96 bytes of each tile; the scales are untouched.
#pragma once

#include "basalt/kernels/q80p.cuh"

#include <cstdint>

namespace basalt::kernels::i8p {

constexpr int kIn = 2048;                 // values a row
constexpr int kBlocks = kIn / 32;
constexpr int kRowBytes = kIn;
constexpr int kTile = 128;                // values (and bytes) a tile
// byte offsets of block b's planes in a row
__host__ __device__ constexpr int nib_at(int b) { return kTile * (b / 4) + 16 * (b % 4); }
__host__ __device__ constexpr int top_at(int b) { return kTile * (b / 4) + 64 + 8 * (b % 4); }
__host__ __device__ constexpr int low_at(int b) { return kTile * (b / 4) + 96 + 8 * (b % 4); }

// The raw words of block b of a row: its four nibble words, its two words of bits 2..3 and of bits 0..1.
struct Block {
    uint4 nib;
    uint2 top, low;
};

// A quarter holds eight values. Each word carries one byte per dot-product lane.
__device__ __forceinline__ uint32_t high_word(uint32_t nib, uint32_t top, int word) {
    const uint32_t hi = (nib >> (4 * (word & 1))) & 0x0f0f0f0fu;
    return (hi << 2) | ((top >> (2 * (word & 3))) & 0x03030303u);
}

__device__ __forceinline__ uint32_t code_word(uint32_t nib, uint32_t top, uint32_t low, int word) {
    const uint32_t lo = (low >> (2 * (word & 3))) & 0x03030303u;
    return ((high_word(nib, top, word) << 2) | lo) ^ 0x80808080u;
}

// The block's codes u >> 2, one per byte.
__device__ __forceinline__ void hi6(const Block& b, uint32_t (&h)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = high_word(n[j / 2], j < 4 ? b.top.x : b.top.y, j);
}

// The original signed codes in the same order.
__device__ __forceinline__ void codes(const Block& b, uint32_t (&q)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w};
#pragma unroll
    for (int j = 0; j < 8; ++j)
        q[j] = code_word(n[j / 2], j < 4 ? b.top.x : b.top.y, j < 4 ? b.low.x : b.low.y, j);
}

}  // namespace basalt::kernels::i8p
