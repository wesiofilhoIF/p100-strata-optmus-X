// src/kernels/cuda/q8_sm60.cuh - a Q8_0 decode GEMV for Pascal GP100 (compute capability 6.0), opt-in with
// STRATA_Q8_SM60=1.  Included by native_mmvq.cu, and by a standalone parity/speed check, so both run this code.
//
// Reads the packed planes of STRATA_Q8_PACKED (the SAME int8 values row-major, n_in bytes per row, then one fp16 scale
// per 32 of them) for every Q8_0 dense matrix and the head, whatever their shape.  Why the packed kernel above is slow
// on a GP100 die (measured on PH402, 1050 MHz: ~137 GB/s for the dense projections, ~160 for the head, against
// 220-270 for this layout): one workgroup per row, eight bytes per thread per pass and a __syncthreads() per row - a
// 2560-wide row is 80 blocks, so the reduction costs more than the row - and the window's activations read as single
// ints, because a q8_1 block is 36 bytes and its values start at byte 4.
//
// Here:
//   * a workgroup first copies the window's activations into shared memory as an int8 plane per column and a float
//     scale per 32 (once; the workgroup then loops over rows), so every activation read is a 16-byte shared load;
//   * TPR threads own a row (a whole warp for n_in >= 2048, a half or a quarter for narrower rows) and read its
//     weights 16 bytes at a time through the read-only cache; the dot of 4 ints is STRATA_DP4A (vmad on sm_60);
//   * the sum is a shuffle within those TPR lanes - no shared memory, no barrier per row.
// The per-32 products are added in another order than the exact kernels', so outputs are not bitwise theirs (float
// rounding only; the int8 dots are exact).
#pragma once

#include "strata/core/emulate.hpp"

namespace q8sm60 {

constexpr int THREADS = 256;
constexpr std::size_t MAX_SMEM = 48 * 1024;   // a Pascal workgroup's static + dynamic limit
constexpr int MAX_COLS = 8;                        // columns of one launch (a window of 9..16 rows runs in passes)

inline std::size_t smem_bytes(int ncols, int n_in) {
    return std::size_t(ncols) * std::size_t(n_in) + std::size_t(ncols) * std::size_t(n_in / 32) * sizeof(float);
}

inline std::size_t device_max_smem() {
    static std::size_t cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return MAX_SMEM;
    }
    if (cache[dev] == 0) {
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            optin > int(MAX_SMEM)) {
            cache[dev] = std::size_t(optin);
        } else {
            cudaGetLastError();
            cache[dev] = MAX_SMEM;
        }
    }
    return cache[dev];
}

template<int NCOLS, int TPR>
__launch_bounds__(THREADS)
__global__ void kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8sm60_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm60_smem);                         // [NCOLS][n_in]
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);       // [NCOLS][n_in / 32]
    const int nb = n_in / 32;
    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {               // column j = b / nb, block b % nb
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
    __syncthreads();

    constexpr int RPB = THREADS / TPR;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const int nch = n_in / 16;                                                   // 16-byte chunks, two per block
    const int groups = (n_out + RPB - 1) / RPB;
    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
        if (row < n_out) {
            const int4* w = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
            const half* d = dpl + std::size_t(row) * nb;
            for (int c = lane; c < nch; c += TPR) {
                const int4 wv = __ldg(w + c);
                const float dw = __half2float(d[c >> 1]);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[c];
                    int s = STRATA_DP4A(wv.x, xv.x, 0);
                    s = STRATA_DP4A(wv.y, xv.y, s);
                    s = STRATA_DP4A(wv.z, xv.z, s);
                    s = STRATA_DP4A(wv.w, xv.w, s);
                    acc[j] += dw * sd[j * nb + (c >> 1)] * float(s);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {                                       // every lane takes part, row or not
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

// STRATA_Q8_SM60_EXACT=1 (with STRATA_Q8_SM60=1): the same packed planes, the same activation staging and one warp per
// row, but native_small_mmvq_kernel's arithmetic (native_mmvq.cu), so every output is bitwise the exact kernels'.  That
// kernel runs a row on 4 warps x 32 threads; thread tid takes the blocks tid / 4 + 32 k at ints 2 (tid % 4) and
// 2 (tid % 4) + 1 (sumi = dp4a(v0, u0, 0), then dp4a(v1, u1, sumi); tmp += d0 * d1 * float(sumi)), then warp 0 adds
// warps 1, 2, 3 in that order and runs warp_sum (xor 16 .. 1).  Here lane L of the row's warp carries the four threads
// L, L + 32, L + 64, L + 96 (blocks L / 4 + 8 w of each run of 32) as acc[.][w] and adds them in the same order before the
// same butterfly.  Its multi-column kernels are bitwise the single-column one, so one twin covers every column count.
template<int NCOLS>
__launch_bounds__(THREADS)
__global__ void kernel_exact(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8sm60_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm60_smem);                         // [NCOLS][n_in]
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);       // [NCOLS][n_in / 32]
    const int nb = n_in / 32;
    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
    __syncthreads();
    constexpr int RPB = THREADS / 32;
    const int lane = int(threadIdx.x) % 32;
    const int rloc = int(threadIdx.x) / 32;
    const int kq = 2 * (lane % 4);                                               // the thread's first int of a block
    const int groups = (n_out + RPB - 1) / RPB;
    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS][4];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int w = 0; w < 4; ++w) acc[j][w] = 0.0f;
        if (row < n_out) {
            const int8_t* wrow = qs + std::size_t(row) * n_in;
            const half* d = dpl + std::size_t(row) * nb;
            for (int base = 0; base < nb; base += 32) {                          // one pass of the exact kernel's loop
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int kbx = base + lane / 4 + 8 * w;                     // thread lane + 32 w's block of this pass
                    if (kbx < nb) {
                        const int2 wv = __ldg(reinterpret_cast<const int2*>(wrow + std::size_t(kbx) * 32 + 4 * kq));
                        const float d0 = __half2float(d[kbx]);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const int2 xv = *reinterpret_cast<const int2*>(sx + std::size_t(j) * n_in + std::size_t(kbx) * 32 + 4 * kq);
                            int sumi = STRATA_DP4A(wv.x, xv.x, 0);
                            sumi = STRATA_DP4A(wv.y, xv.y, sumi);
                            const float d1 = sd[j * nb + kbx];
                            acc[j][w] += d0 * d1 * float(sumi);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {                                       // every lane takes part, row or not
            float v = acc[j][0];
            v += acc[j][1];
            v += acc[j][2];
            v += acc[j][3];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

inline bool exact_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_Q8_SM60_EXACT");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q8 sm60: the bitwise twin of the exact kernels (STRATA_Q8_SM60_EXACT=1)\n");
        return yes;
    }();
    return v;
}

// One workgroup per SM would leave too few rows in flight on a 48-SM die; four per SM is what Pascal measured best,
// and six per SM measured best on Volta's 80 SMs (STRATA_Q8_SM60_BPS overrides it).
// ===================== STRATA_Q8_SM60_HFMA2=1 (opt-in, cc 6.0 only; with STRATA_Q8_SM60=1) =====================
// From P100-Strata-Special-Kernels (MIT, qwen4-q6k-and-qwen38-nvfp4/src/q8_sm60.cuh, 16/12/2026): the same packed planes,
// int8 -> half2 by PRMT + HSUB2 and the 32-element block's dot in __hfma2 (GP100 runs FP16 at twice the FP32 rate).  The
// activations are staged as x/128 in fp16 with an XOR swizzle (no bank conflicts) and tiled along K when the window's
// planes pass 32 KB.  The dot of one block is summed in fp16, so the output is NOT bitwise the int8 kernel's: about
// 1e-3 relative error in the worst block; measure it (KL / greedy identity) on a P100 before trusting it.  The default
// q8sm60::kernel above is unchanged.
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}




__device__ __forceinline__ void q8_u32_to_h2(uint32_t q4, __half2& h01, __half2& h23) {
    const uint32_t u4 = q4 ^ 0x80808080u;
    const uint32_t b01 = prmt(u4, 0x64006400u, 0x5150u);
    const uint32_t b23 = prmt(u4, 0x64006400u, 0x5352u);
    const uint32_t c1152_u = 0x64806480u;
    const __half2 c1152 = *reinterpret_cast<const __half2*>(&c1152_u);
    h01 = __hsub2(*reinterpret_cast<const __half2*>(&b01), c1152);
    h23 = __hsub2(*reinterpret_cast<const __half2*>(&b23), c1152);
}

__device__ __forceinline__ void x_u32_to_h2_div128(uint32_t q4, __half2& h01, __half2& h23) {
    const uint32_t u4 = q4 ^ 0x80808080u;
    const uint32_t b01 = prmt(u4, 0x48004800u, 0x5150u);
    const uint32_t b23 = prmt(u4, 0x48004800u, 0x5352u);
    const uint32_t c9_u = 0x48804880u;
    const __half2 c9 = *reinterpret_cast<const __half2*>(&c9_u);
    h01 = __hsub2(*reinterpret_cast<const __half2*>(&b01), c9);
    h23 = __hsub2(*reinterpret_cast<const __half2*>(&b23), c9);
}

// Zero-padding XOR-swizzled uint4 slot index for 32-elem block lb and chunk i (0..3) -> 0 bank conflicts on uint4 LDS!
__device__ __forceinline__ int swz_u4(int lb, int i) {
    return lb * 4 + (i ^ ((lb >> 1) & 3));
}

inline int tile_b_for(int nb, int ncols, int tpr) {
    // Per 32-elem block per col: 64 B (s16x2) + 4 B (float sd) = 68 B.
    // Keep single-tile <= 28 KB (>= 2 CTAs/SM on GP100's 64 KB smem); tile larger K (e.g. 4096 @ T>=4) to <= 20 KB (3 CTAs/SM).
    const std::size_t full_bytes = std::size_t(ncols) * std::size_t(nb) * 68u;
    if (full_bytes <= 32768u) return nb;
    const int max_b = int(20480u / (68u * std::size_t(ncols)));
    int tb = (max_b / tpr) * tpr;
    if (tb < tpr) tb = tpr;
    return tb < nb ? tb : nb;
}

inline std::size_t smem_bytes_tiled(int ncols, int tile_b) {
    return std::size_t(ncols) * std::size_t(tile_b) * (64u + sizeof(float));
}

// Eligibility check used by native_q8_0_inplace_eligible (always true for n_in % 32 == 0 since we tile K).

template<int NCOLS, int TPR>
__launch_bounds__(THREADS, 4)
__global__ void kernel_hfma2(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out, int tile_b) {
    extern __shared__ int4 q8sm60_smem[];
    uint4* sx_u4 = reinterpret_cast<uint4*>(q8sm60_smem);
    const int nb = n_in / 32;
    const std::size_t col_u4 = std::size_t(tile_b) * 4u;
    float* sd = reinterpret_cast<float*>(sx_u4 + std::size_t(NCOLS) * col_u4);

    constexpr int RPB = THREADS / TPR;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const int groups = (n_out + RPB - 1) / RPB;

    auto stage_tile = [&](int b0, int cur_b) {
        for (int idx = int(threadIdx.x); idx < NCOLS * cur_b; idx += THREADS) {
            const int j = idx / cur_b, lb = idx % cur_b;
            const Q81Block* xb = x + std::size_t(j) * nb + (b0 + lb);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
            uint4* col_dst = sx_u4 + std::size_t(j) * col_u4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                __half2 h0, h1, h2, h3;
                x_u32_to_h2_div128(v0, h0, h1);
                x_u32_to_h2_div128(v1, h2, h3);
                col_dst[swz_u4(lb, i)] = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
            }
            sd[j * tile_b + lb] = 128.0f * __low2float(xb->ds);
        }
        __syncthreads();
    };

    const bool single_tile = (nb <= tile_b);
    if (single_tile) stage_tile(0, nb);

    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += tile_b) {
            const int cur_b = (b0 + tile_b < nb) ? tile_b : (nb - b0);
            if (!single_tile) stage_tile(b0, cur_b);

            if (row < n_out) {
                const uint4* w4 = reinterpret_cast<const uint4*>(qs + std::size_t(row) * n_in) + std::size_t(b0) * 2u;
                const half* dr = dpl + std::size_t(row) * nb + b0;
                for (int lb = lane; lb < cur_b; lb += TPR) {
                    const uint4 a = __ldg(w4 + 2 * lb);
                    const uint4 b = __ldg(w4 + 2 * lb + 1);
                    const float dw = __half2float(__ldg(dr + lb));
                    __half2 p0[NCOLS], p1[NCOLS];

                    {
                        __half2 w0, w1, w2, w3;
                        q8_u32_to_h2(a.x, w0, w1);
                        q8_u32_to_h2(a.y, w2, w3);
                        const int u0 = swz_u4(lb, 0);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[std::size_t(j) * col_u4 + u0];
                            __half2 s = __hmul2(w0, *reinterpret_cast<const __half2*>(&xv.x));
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p0[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        q8_u32_to_h2(a.z, w0, w1);
                        q8_u32_to_h2(a.w, w2, w3);
                        const int u1 = swz_u4(lb, 1);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[std::size_t(j) * col_u4 + u1];
                            __half2 s = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), p0[j]);
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p0[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        q8_u32_to_h2(b.x, w0, w1);
                        q8_u32_to_h2(b.y, w2, w3);
                        const int u2 = swz_u4(lb, 2);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[std::size_t(j) * col_u4 + u2];
                            __half2 s = __hmul2(w0, *reinterpret_cast<const __half2*>(&xv.x));
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p1[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
                    {
                        __half2 w0, w1, w2, w3;
                        q8_u32_to_h2(b.z, w0, w1);
                        q8_u32_to_h2(b.w, w2, w3);
                        const int u3 = swz_u4(lb, 3);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            const uint4 xv = sx_u4[std::size_t(j) * col_u4 + u3];
                            __half2 s = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), p1[j]);
                            s = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), s);
                            s = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), s);
                            p1[j] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), s);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const float2 pf = __half22float2(__hadd2(p0[j], p1[j]));
                        acc[j] = fmaf(dw * sd[j * tile_b + lb], pf.x + pf.y, acc[j]);
                    }
                }
            }
            if (!single_tile) __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

inline bool hfma2_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_Q8_SM60_HFMA2");
        if (e == nullptr || e[0] != '1') return false;
        int dev = 0, maj = 0, mnr = 0;
        const bool p100 = cudaGetDevice(&dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && maj == 6 && mnr == 0;
        if (!p100) cudaGetLastError();
        // GP10x parts other than GP100 run FP16 at 1/64 rate: the switch is ignored there
        std::fprintf(stderr, "strata q8 sm60: STRATA_Q8_SM60_HFMA2=1 %s\n", p100 ? "on (FP16 block dots, not bitwise the int8 kernel)"
                                                                                  : "ignored: not a compute capability 6.0 device");
        return p100;
    }();
    return on;
}

inline int blocks_per_sm() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_Q8_SM60_BPS");
        return e ? std::atoi(e) : 0;
    }();
    if (env > 0) return env;
#if !defined(__HIPCC__)
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 4;
    }
    if (cache[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cache[dev] = ::strata::cc_of(major, minor) == 70 ? 6 : 4;
        } else {
            cudaGetLastError();
            return 4;
        }
    }
    return cache[dev];
#else
    return 4;
#endif
}

inline int sm_count() {
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 48;
    }
    if (cache[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) {
            cache[dev] = n;
        } else {
            cudaGetLastError();
            cache[dev] = 48;
        }
    }
    return cache[dev];
}

template<int NCOLS, int TPR>
inline bool configure_smem(std::size_t smem) {
    static std::size_t configured[64] = {};
    static bool carveout_done[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return smem <= MAX_SMEM;
    }
    if (!carveout_done[dev]) {
#if !defined(__HIPCC__)
        (void) cudaFuncSetAttribute(kernel<NCOLS, TPR>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
#endif
        carveout_done[dev] = true;
    }
    if (smem > MAX_SMEM && smem > configured[dev]) {
        if (cudaFuncSetAttribute(kernel<NCOLS, TPR>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        configured[dev] = smem;
    }
    return true;
}

// the same two attributes for the bitwise twin (STRATA_Q8_SM60_EXACT=1), which is its own kernel
template<int NCOLS>
inline bool configure_smem_exact(std::size_t smem) {
    static std::size_t configured[64] = {};
    static bool carveout_done[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return smem <= MAX_SMEM;
    }
    if (!carveout_done[dev]) {
#if !defined(__HIPCC__)
        (void) cudaFuncSetAttribute(kernel_exact<NCOLS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
#endif
        carveout_done[dev] = true;
    }
    if (smem > MAX_SMEM && smem > configured[dev]) {
        if (cudaFuncSetAttribute(kernel_exact<NCOLS>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        configured[dev] = smem;
    }
    return true;
}

template<int NCOLS, int TPR>
bool launch_one(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const std::size_t smem = smem_bytes(NCOLS, n_in);
    if (exact_on()) {   // one warp per row whatever the width (the exact kernels' arithmetic, see kernel_exact)
        if (!configure_smem_exact<NCOLS>(smem)) return false;
        const int groups = (n_out + THREADS / 32 - 1) / (THREADS / 32);
        const int grid = (std::min)(groups, sm_count() * blocks_per_sm());
        kernel_exact<NCOLS><<<unsigned(grid), THREADS, smem, s>>>(qs, d, x, y, n_in, n_out);
        return true;
    }
    if (!configure_smem<NCOLS, TPR>(smem)) return false;
    constexpr int RPB = THREADS / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    if (hfma2_on()) {
        const int nb = n_in / 32;
        const int tb = tile_b_for(nb, NCOLS, TPR);
        const std::size_t smem_h = smem_bytes_tiled(NCOLS, tb);
        if (smem_h > MAX_SMEM) return false;
        const int grid_h = (nb <= tb) ? (std::min)(groups, sm_count() * blocks_per_sm()) : groups;
        kernel_hfma2<NCOLS, TPR><<<unsigned(grid_h), THREADS, smem_h, s>>>(qs, d, x, y, n_in, n_out, tb);
        return true;
    }
    if (!configure_smem<NCOLS, TPR>(smem)) return false;
    const int grid = (std::min)(groups, sm_count() * blocks_per_sm());
    kernel<NCOLS, TPR><<<unsigned(grid), THREADS, smem, s>>>(qs, d, x, y, n_in, n_out);
    return true;
}

template<int NCOLS>
bool launch_cols(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (n_in >= 2048) return launch_one<NCOLS, 32>(qs, d, x, y, n_in, n_out, s);
    else if (n_in >= 1024) return launch_one<NCOLS, 16>(qs, d, x, y, n_in, n_out, s);
    else return launch_one<NCOLS, 8>(qs, d, x, y, n_in, n_out, s);
}

// false: a shape this kernel does not take (the caller runs its usual kernel)
inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t s) {
    if (n_in % 32 != 0 || n_in < 128 || ncols < 1 || ncols > MAX_COLS || smem_bytes(ncols, n_in) > device_max_smem()) return false;
    switch (ncols) {
        case 1: return launch_cols<1>(qs, d, x, y, n_in, n_out, s);
        case 2: return launch_cols<2>(qs, d, x, y, n_in, n_out, s);
        case 3: return launch_cols<3>(qs, d, x, y, n_in, n_out, s);
        case 4: return launch_cols<4>(qs, d, x, y, n_in, n_out, s);
        case 5: return launch_cols<5>(qs, d, x, y, n_in, n_out, s);
        case 6: return launch_cols<6>(qs, d, x, y, n_in, n_out, s);
        case 7: return launch_cols<7>(qs, d, x, y, n_in, n_out, s);
        default: return launch_cols<8>(qs, d, x, y, n_in, n_out, s);
    }
}

// GGUF Q8_0 blocks (34 bytes, 2-byte aligned) -> the packed planes, on the device (the head's 0.6 GiB stays off the host)
__global__ void pack_kernel(const Q80Block* __restrict__ blocks, int8_t* __restrict__ qs, half* __restrict__ d,
                            std::size_t count) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const Q80Block& src = blocks[b];
    const uint16_t* in = reinterpret_cast<const uint16_t*>(src.qs);
    uint16_t* out = reinterpret_cast<uint16_t*>(qs + b * 32);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = in[i];
    d[b] = src.d;
}

} // namespace q8sm60
