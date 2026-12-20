// src/kernels/cuda/iq3_window.cuh - a decode window's product against an IQ3_S or IQ3_XXS matrix: up to 16 columns of
// q8_1 activations on the int8 tensor cores, the matrix read once.  It is mmvq_iq3s_mma_kernel's scheme (iq_kernels_mma.cuh)
// with a second mma per decoded weight fragment for columns 8..15, and IQ3_XXS's decode beside IQ3_S's: a block owns 32
// rows and walks K two blocks at a time, the slot's weights and the columns' sixteen q8_1 blocks cp.async'd two slots
// ahead; warp w takes sub-block w of every block and keeps one sum per reference lane, so a column's sum order is
// mmvq_multi_kernel's.  Included at the end of iq_kernels.cu.
#pragma once

#include <mutex>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kW3Cols = 16, kW3Rows = 32, kW3Stages = 3;
template<int TY> struct W3Cfg {
    static constexpr int BS = TY == 21 ? 110 : 98;                 // bytes of a 256-value block
    static constexpr int SEG = 2 * BS;                             // bytes of a row per slot
    static constexpr int WBYTES = kW3Rows * SEG;
    static constexpr int SLOT = WBYTES + kW3Cols * kM3ColWords * 4;
    static constexpr int RING = kW3Stages * SLOT;
    static constexpr int GRID = TY == 21 ? 512 * 2 : 256 * 4;      // IQ3_S: a grid entry's four values as nibbles (two blocks per SM)
    static constexpr int SMEM = RING + GRID;
};
static_assert(W3Cfg<21>::SLOT % 16 == 0 && W3Cfg<18>::SLOT % 16 == 0 && W3Cfg<21>::WBYTES % 16 == 0 && W3Cfg<18>::WBYTES % 16 == 0,
              "16-byte copies into the column part");
static_assert(kW3Cols * kW3Rows * 9 * 4 <= W3Cfg<18>::RING, "the partial sums reuse the ring");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// four nibbles to four bytes
__device__ __forceinline__ uint32_t w3_nib(uint32_t v) {
    const uint32_t x = (v | (v << 8)) & 0x00FF00FFu;
    return (x | (x << 4)) & 0x0F0F0F0Fu;
}
template<int TY>
__device__ __forceinline__ void w3_decode(const uint8_t* bp, int ib, int t, const void* grid, uint32_t& lo, uint32_t& hi, int& ls,
                                          float& dw) {
    if constexpr (TY == 21) {
        const uint16_t* g16 = (const uint16_t*) grid;
        const uint32_t qh = bp[66 + ib];
        const uint16_t* s16 = (const uint16_t*) (bp + 74 + 4 * ib);
        const uint32_t sg = (uint32_t) s16[0] | ((uint32_t) s16[1] << 16);
        lo = gm_signed(w3_nib(g16[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)]), (sg >> (4 * t)) & 15u);
        hi = gm_signed(w3_nib(g16[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)]), (sg >> (16 + 4 * t)) & 15u);
        ls = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
        dw = __half2float(*(const __half*) bp);
    } else {
        gm_decode(bp, ib, t, (const uint32_t*) grid, lo, hi, ls, dw);
    }
}
// One slot for warp w: blocks 2c and 2c + 1, sub-block w of each.  acc[cb][mt][IIB + s][q]: columns 8 cb + 2 t + (q & 1),
// rows 16 mt + g (q < 2) or + 8.
template<int TY, int IIB>
__device__ __forceinline__ void w3_slot(float (&acc)[2][2][4][4], const uint8_t* slot, const void* s_grid, int ncols, int w, int g,
                                        int t) {
    using C = W3Cfg<TY>;
    const uint32_t* sx = (const uint32_t*) (slot + C::WBYTES);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 8 * s + w;   // the slot's q8_1 block
        uint32_t a[2][4];
        int ls[2][2];
        float dw[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                w3_decode<TY>(slot + (16 * mt + 8 * h + g) * C::SEG + C::BS * s, w, t, s_grid, a[mt][h], a[mt][2 + h], ls[mt][h],
                              dw[mt][h]);
#pragma unroll
        for (int cb = 0; cb < 2; ++cb) {
            const int c0 = 8 * cb;
            if (c0 >= ncols) break;
            uint32_t b0 = 0, b1 = 0;
            if (c0 + g < ncols) {
                const uint32_t* xp = sx + (c0 + g) * kM3ColWords + 9 * k;
                b0 = xp[1 + t];
                b1 = xp[5 + t];
            }
            const float d8a = c0 + 2 * t < ncols ? __low2float(*(const half2*) (sx + (c0 + 2 * t) * kM3ColWords + 9 * k)) : 0.0f;
            const float d8b =
                c0 + 2 * t + 1 < ncols ? __low2float(*(const half2*) (sx + (c0 + 2 * t + 1) * kM3ColWords + 9 * k)) : 0.0f;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int si[4];
                gm_mma(si, a[mt], b0, b1);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int sumi = si[q];
                    if constexpr (TY == 21) sumi *= ls[mt][q >> 1];
                    else sumi = (ls[mt][q >> 1] * sumi + sumi / 2) / 2;
                    const float d = dw[mt][q >> 1] * ((q & 1) ? d8b : d8a);
                    acc[cb][mt][IIB + s][q] += d * sumi;
                }
            }
        }
    }
}
#endif

template<int TY>
__global__ void __launch_bounds__(256, 2) iq3_window_kernel(const uint8_t* __restrict__ W, size_t rb, const block_q8_1* __restrict__ X,
                                                            float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = W3Cfg<TY>;
    extern __shared__ __align__(16) uint8_t s_w3[];
    void* s_grid = s_w3 + C::RING;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += 256) {
            const uint32_t v = iq3s_grid[i];
            ((uint16_t*) s_grid)[i] = (uint16_t) ((v & 15u) | ((v >> 4) & 0xF0u) | ((v >> 8) & 0xF00u) | ((v >> 12) & 0xF000u));
        }
    } else {
        ((uint32_t*) s_grid)[tid] = iq3xxs_grid[tid];
    }
    const int row0 = blockIdx.x * kW3Rows;
    const int nch = n_in / 512;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;
    const bool x16 = (((size_t) xb | col_bytes) & 15) == 0;
    auto issue_w = [&](int c) {
        uint8_t* d = s_w3 + (c % kW3Stages) * C::SLOT;
        const uint8_t* src = W + (size_t) c * C::SEG;
        if (w4) {
            for (int q = tid; q < kW3Rows * (C::SEG / 4); q += 256) {
                const int rr = q / (C::SEG / 4), wq = q - rr * (C::SEG / 4);
                gm_cp4(d + rr * C::SEG + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < kW3Rows * (C::SEG / 2); q += 256) {
                const int rr = q / (C::SEG / 2), wq = q - rr * (C::SEG / 2);
                *(uint16_t*) (d + rr * C::SEG + 2 * wq) = *(const uint16_t*) (src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_w3 + (c % kW3Stages) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (x16) {
            for (int q = tid; q < ncols * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                gm_cp16(d + cc * (kM3ColWords * 4) + 16 * wq, src + cc * col_bytes + 16 * wq);
            }
        } else {
            for (int q = tid; q < ncols * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                gm_cp4(d + cc * (kM3ColWords * 4) + 4 * wq, src + cc * col_bytes + 4 * wq);
            }
        }
    };
    // weights (constant) before pdl_wait, activations after it
#pragma unroll
    for (int c = 0; c < kW3Stages - 1; ++c)
        if (c < nch) issue_w(c);
    pdl_wait();
#pragma unroll
    for (int c = 0; c < kW3Stages - 1; ++c) {
        if (c < nch) issue_x(c);
        gm_commit();
    }
    float acc[2][2][4][4];
#pragma unroll
    for (int cb = 0; cb < 2; ++cb)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[cb][mt][i][q] = 0.0f;
    for (int c = 0; c < nch; ++c) {
        gm_wait<kW3Stages - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % kW3Stages is free again
        if (c + kW3Stages - 1 < nch) {
            issue_w(c + kW3Stages - 1);
            issue_x(c + kW3Stages - 1);
        }
        gm_commit();
        const uint8_t* slot = s_w3 + (c % kW3Stages) * C::SLOT;
        if (c & 1) w3_slot<TY, 2>(acc, slot, s_grid, ncols, w, g, t);
        else w3_slot<TY, 0>(acc, slot, s_grid, ncols, w, g, t);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_w3;   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int cb = 0; cb < 2; ++cb)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = 16 * mt + 8 * (q >> 1) + g, col = 8 * cb + 2 * t + (q & 1);
                const float lo = acc[cb][mt][0][q] + acc[cb][mt][2][q];
                const float hi = acc[cb][mt][1][q] + acc[cb][mt][3][q];
                s_part[(col * kW3Rows + row) * 9 + w] = lo + hi;
            }
    __syncthreads();
    for (int idx = tid; idx < kW3Cols * kW3Rows; idx += 256) {
        const int row = idx % kW3Rows, col = idx / kW3Rows;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * kW3Rows + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            y[(size_t) col * n_out + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

}  // namespace

bool iq3_window_supported(int ggml_type, int n_in) noexcept {
    return (ggml_type == 18 || ggml_type == 21) && n_in > 0 && n_in % 512 == 0 && mmvq_mma_sms() > 0;
}

void iq3_window(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!iq3_window_supported(ggml_type, n_in) || ncols < 1 || ncols > kW3Cols)
        throw std::invalid_argument("iq3_window: IQ3_S or IQ3_XXS, n_in a multiple of 512, 1..16 columns");
    static std::once_flag once;
    std::call_once(once, [] {
        cudaFuncSetAttribute(iq3_window_kernel<18>, cudaFuncAttributeMaxDynamicSharedMemorySize, W3Cfg<18>::SMEM);
        cudaFuncSetAttribute(iq3_window_kernel<21>, cudaFuncAttributeMaxDynamicSharedMemorySize, W3Cfg<21>::SMEM);
    });
    const size_t rb = iq_row_bytes(ggml_type, n_in);
    const dim3 grid((unsigned) ((n_out + kW3Rows - 1) / kW3Rows));
    if (ggml_type == 21)
        launch_pdl(iq3_window_kernel<21>, grid, dim3(256), (size_t) W3Cfg<21>::SMEM, (cudaStream_t) stream, (const uint8_t*) w, rb,
                   (const block_q8_1*) x_q8_1, y, n_in, n_out, ncols);
    else
        launch_pdl(iq3_window_kernel<18>, grid, dim3(256), (size_t) W3Cfg<18>::SMEM, (cudaStream_t) stream, (const uint8_t*) w, rb,
                   (const block_q8_1*) x_q8_1, y, n_in, n_out, ncols);
}

}  // namespace basalt::kernels
