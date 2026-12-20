// src/kernels/cuda/h2_expert_sm60.cu - see include/strata/kernels/h2_expert_sm60.hpp.
//
// The prompt's experts as half2 tiles for compute capability 6.0 (no dp4a, no tensor cores; HFMA2 does two FP16 multiply-adds per lane and cycle).
// Derived from Project Neo (github.com/JahadTK/Project-Neo at aac8a09): k_gemmC and its stage loads (engine/src/gemmc.cuh), the compact tables and the
// grid decode (gemml.cuh, gemmn.cuh), the activation scaling (gemm.cu, k_xprep) and the lane-sliced layouts (d2l.cuh, i3l.cuh).  MIT license, at the end.
//
// What is different here:
// - the lane-sliced weights are made per group in a scratch (h2_pack_kernel), not at load: Strata's expert slots are also read by the decode
//   kernels, the few-row experts, the CPU pool and the expert cache, which all read GGUF blocks;
// - the tile table is a kernel argument (h2::Tiles), found by a search over at most 16 experts: nothing is uploaded per group;
// - only the expert types (no minimum, no split K, one block per 256 weight rows x 64 tokens).
//
// FP16 and its bounds: a weight is d * q, q an integer of the grids with |q| <= 62, exact in FP16; d stays FP32.  The activations are scaled per (row,
// 256 values) by a power of two so that the largest is in [8, 16), then rounded to FP16 once.  A half of an accumulator sums at most 16 products
// before it is added to the FP32 sum: below 16 * 62 * 16 = 15872 < 65504.
#include "strata/kernels/h2_expert_sm60.hpp"
#include "strata/kernels/h2_expert_layout.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if defined(__CUDA_ARCH__) && defined(__USE_FAST_MATH__)
#error "h2_expert_sm60.cu: the FP16 activations may be subnormal: do not build with --use_fast_math"
#endif

namespace strata::kernels {
namespace {
using h2::kGroupMax;
static_assert(kGroupMax == kH2GroupMax, "one group size");

__device__ __forceinline__ float h2_h(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
__device__ __forceinline__ half2 h2_as(uint32_t v) { half2 h; *(uint32_t*) &h = v; return h; }
__device__ __forceinline__ uint32_t h2_u(half2 h) { return *(const uint32_t*) &h; }

// ---------------------------------------------------------------- a group's GGUF experts -> lane-sliced copies in the scratch
struct H2PackArgs {
    const uint8_t* blob[kGroupMax];
    uint8_t* dst;
    size_t stride;             // of an expert in dst
    size_t off0, off1;         // rows [0, r1) of the matrix at blob + off0, rows [r1, rows) at blob + off1
    size_t rb;
    int rows, r1, slices, n;   // slices of 64 values per row
};
template <int T>
__global__ void __launch_bounds__(256) h2_pack_kernel(H2PackArgs a) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per slice
    const int64_t per = (int64_t) a.rows * a.slices;
    if (t >= per * a.n) return;
    const int e = (int) (t / per);
    const int64_t o = t - e * per;
    const int r = (int) (o / a.slices), i = (int) (o % a.slices);
    const uint8_t* src = a.blob[e] + (r < a.r1 ? a.off0 + (size_t) r * a.rb : a.off1 + (size_t) (r - a.r1) * a.rb);
    h2::pack_slice<T>(src, a.dst + (size_t) e * a.stride + (size_t) r * a.rb, i);
}

// ---------------------------------------------------------------- activations: FP16, scaled per (row, 256 values)
// One warp per (row, 256-value block).  GU: the rows are gate/up products [gate | up], the values silu(gate) * up.
template <bool GU>
__global__ void __launch_bounds__(256) h2_scale_kernel(const void* __restrict__ in, int64_t rows, int K, __half* __restrict__ xh, float* __restrict__ sinv) {
    const int nb = K / 256, lane = threadIdx.x & 31;
    const int64_t w = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w >= rows * nb) return;
    const int64_t r = w / nb;
    const int b = (int) (w % nb), k = b * 256 + lane * 8;
    float v[8];
    if constexpr (GU) {
        const float* g = (const float*) in + r * 2 * K + k;
        const float4 g0 = *(const float4*) g, g1 = *(const float4*) (g + 4), u0 = *(const float4*) (g + K), u1 = *(const float4*) (g + K + 4);
        const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w}, uv[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = gv[e] / (1.0f + __expf(-gv[e])) * uv[e];   // (swiglu_il_kernel's expression)
    } else {
        const uint4 x = *(const uint4*) ((const __half*) in + r * K + k);
        const uint32_t xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) v[2 * e] = __low2float(h2_as(xv[e])), v[2 * e + 1] = __high2float(h2_as(xv[e]));
    }
    float mx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(v[e]));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    int ex = 4;
    if (mx > 0.f && mx <= 3.0e38f) frexpf(mx, &ex);   // mx = f 2^ex, f in [0.5, 1)
    const int s = h2::scale_exp(ex);
    const float sc = ldexpf(1.f, s);
    uint32_t h[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) h[e] = h2_u(__floats2half2_rn(v[2 * e] * sc, v[2 * e + 1] * sc));
    *(uint4*) (xh + r * K + k) = make_uint4(h[0], h[1], h[2], h[3]);
    if (lane == 0) sinv[r * nb + b] = ldexpf(1.f, -s);
}

// ---------------------------------------------------------------- tables in shared memory
template <int T> __host__ __device__ constexpr int h2_grid_words() { return T == 16 ? 512 : T == 17 ? 1024 : T == 22 ? 2048 : T == 18 ? 256 : 512; }
template <int T> __host__ __device__ constexpr bool h2_iq2() { return T == 16 || T == 17 || T == 22; }
template <int T> __host__ __device__ constexpr bool h2_ks() { return T == 16 || T == 17 || T == 18; }   // signs through ksigns_iq2xs
// IQ2 grids: 2 bits per value (the grids hold 8, 25 and 43 only), FP16 pairs of 2 codes, FP16 sign bits of 4 values
template <int T> __host__ __device__ constexpr int h2_tab_words() {
    return (h2_iq2<T>() ? h2_grid_words<T>() / 4 + 16 + 32 : h2_grid_words<T>()) + (h2_ks<T>() ? 32 : 0);
}
template <int T> __device__ __forceinline__ const uint32_t* h2_grid_src() {
    if constexpr (T == 16) return (const uint32_t*) iq2xxs_grid;
    else if constexpr (T == 17) return (const uint32_t*) iq2xs_grid;
    else if constexpr (T == 22) return (const uint32_t*) iq2s_grid;
    else if constexpr (T == 18) return (const uint32_t*) iq3xxs_grid;
    else return (const uint32_t*) iq3s_grid;
}
struct H2Tab {
    const uint16_t* g2;
    const uint32_t* g;
    const uint2* sx;
    const uint8_t* ks;
};
template <int T>
__device__ __forceinline__ H2Tab h2_tab_load(uint32_t* sm) {
    H2Tab tb{};
    const int tid = threadIdx.x;
    constexpr int KS = h2_tab_words<T>() - 32;
    if constexpr (h2_iq2<T>()) {
        constexpr int N = h2_grid_words<T>() / 2;   // grid entries of 8 values
        const uint2* src = (const uint2*) h2_grid_src<T>();
        for (int i = tid; i < N; i += 256) {
            const uint2 v = __ldg(src + i);
            uint32_t a = (v.x >> 4) & 0x03030303u, b = (v.y >> 4) & 0x03030303u;   // 8, 25, 43 -> 0, 1, 2
            a = (a | (a >> 6) | (a >> 12) | (a >> 18)) & 255;
            b = (b | (b >> 6) | (b >> 12) | (b >> 18)) & 255;
            ((uint16_t*) sm)[i] = (uint16_t) (a | (b << 8));
        }
        auto f = [](int c) { return c == 0 ? 0x4800u : c == 1 ? 0x4E40u : 0x5160u; };   // FP16 8, 25, 43
        if (tid < 16) {
            sm[N / 2 + tid] = f(tid & 3) | (f(tid >> 2) << 16);
            ((uint2*) (sm + N / 2 + 16))[tid] =
                make_uint2(((tid & 1) << 15) | ((uint32_t) (tid & 2) << 30), ((tid & 4) << 13) | ((uint32_t) (tid & 8) << 28));
        }
        tb.g2 = (const uint16_t*) sm;
        tb.g = sm + N / 2;
        tb.sx = (const uint2*) (sm + N / 2 + 16);
    } else {
        for (int i = tid; i < h2_grid_words<T>(); i += 256) sm[i] = __ldg(h2_grid_src<T>() + i);
        tb.g = sm;
    }
    if constexpr (h2_ks<T>()) {
        if (tid < 128) ((uint8_t*) (sm + KS))[tid] = ksigns_iq2xs[tid];
        tb.ks = (const uint8_t*) (sm + KS);
    }
    return tb;
}
// 4 grid bytes as two FP16 pairs.  (g, 0x66) are the FP16 bits of 1536 + g, HSUB2 1536 is exact; m holds the sign of value k at bit 8 k + 7
__device__ __forceinline__ void h2_grid4(uint32_t gv, uint32_t m, uint32_t& p0, uint32_t& p1) {
    const half2 c = h2_as(0x66006600u);
    const uint32_t a = __byte_perm(gv, 0x66666666u, 0x5150), b = __byte_perm(gv, 0x66666666u, 0x5352);
    p0 = h2_u(__hsub2(h2_as(a), c)) ^ (__byte_perm(m, 0u, 0x1404) & 0x80008000u);
    p1 = h2_u(__hsub2(h2_as(b), c)) ^ (__byte_perm(m, 0u, 0x3424) & 0x80008000u);
}
__device__ __forceinline__ uint32_t h2_spread(uint32_t s4) { return s4 * 0x10204080u; }   // sign bits e -> bit 8 e + 7
// the values 16 hh .. 16 hh + 15 of the stage as FP16 pairs, and their scale
template <int T>
__device__ __forceinline__ void h2_dec(const h2::Raw& r, int ph, int hh, uint4& v0, uint4& v1, float& d, const H2Tab& tb) {
    d = h2::scale<T>(r, ph, hh, h2_h(r.d));
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        uint32_t ix, sg, p[4];
        h2::group<T>(r, ph, hh, e, ix, sg);
        if constexpr (h2_ks<T>()) sg = tb.ks[sg];
        if constexpr (h2_iq2<T>()) {
            const uint32_t c = tb.g2[ix];
            const uint2 a = tb.sx[sg & 15], b = tb.sx[sg >> 4];
            p[0] = tb.g[c & 15] ^ a.x, p[1] = tb.g[(c >> 4) & 15] ^ a.y, p[2] = tb.g[(c >> 8) & 15] ^ b.x, p[3] = tb.g[c >> 12] ^ b.y;
        } else if constexpr (T == 18) {
            h2_grid4(tb.g[ix & 255], h2_spread(sg & 15), p[0], p[1]);
            h2_grid4(tb.g[ix >> 8], h2_spread(sg >> 4), p[2], p[3]);
        } else {
            h2_grid4(tb.g[ix & 511], sg, p[0], p[1]);
            h2_grid4(tb.g[ix >> 9], sg << 1, p[2], p[3]);
        }
        (e ? v1 : v0) = make_uint4(p[0], p[1], p[2], p[3]);
    }
}

// ---------------------------------------------------------------- long rows (gate/up, K = 2048): NL = 4 slices (8 stages) at a time
// A chunk's 8 slices share their sectors, and what 56 blocks of 256 rows have in use between two slices does not fit the L2 cache: slice by slice every
// sector would come from memory 8 times.  4 neighbouring lanes ask for the same words of one row together: lane a loads slice a of the 4 rows, and
// h2_swap hands every lane the 4 slices of its own row.
constexpr int NL = 4;
struct H2Win {
    uint32_t w[NL][6], p[NL / 2], q, d;   // the slices' words; their 16-bit and 8-bit fields; the FP16 scale they share
};
template <int T>
__device__ __forceinline__ void h2_load4(const uint8_t* __restrict__ row, size_t rb, int i, H2Win& r) {
    const int l = i & 7, a = threadIdx.x & (NL - 1);
    const uint8_t* ch = row + (size_t) (i >> 3) * h2::chunk_bytes(T);
    const uint8_t* wv = ch + 4 * l;
    const uint8_t* hv = ch + (T == 17 ? 128 : 24 * 8) + 2 * l;
#pragma unroll
    for (int j = 0; j < h2::words(T); ++j)
#pragma unroll
        for (int n = 0; n < NL; ++n) r.w[n][j] = __ldg((const uint32_t*) (wv + (int64_t) (n - a) * (int64_t) rb) + j * 8 + a);
    r.p[0] = r.p[1] = r.q = 0;
    if constexpr (T == 17 || T == 21)
#pragma unroll
        for (int n = 0; n < NL / 2; ++n) r.p[n] = __ldg((const uint32_t*) hv + n);
    if constexpr (T == 21) r.q = __ldg((const uint32_t*) (ch + 26 * 8 + l));
    r.d = __ldg((const uint16_t*) (ch + h2::d_off(T)) + (l >> 2));
}
template <int T>
__device__ __forceinline__ void h2_swap(H2Win& r) {
#pragma unroll
    for (int o = 1; o < NL; o <<= 1) {
        const bool odd = threadIdx.x & o;
#pragma unroll
        for (int n = 0; n < NL; ++n)
            if (!(n & o))
#pragma unroll
                for (int j = 0; j < h2::words(T); ++j) {
                    const uint32_t a = r.w[n][j], b = r.w[n + o][j], g = __shfl_xor_sync(0xffffffffu, odd ? a : b, o);
                    r.w[n][j] = odd ? g : a;
                    r.w[n + o][j] = odd ? b : g;
                }
    }
}
template <int T>
__device__ __forceinline__ void h2_next(H2Win& r) {   // the next slice takes the first one's place
#pragma unroll
    for (int n = 0; n + 1 < NL; ++n)
#pragma unroll
        for (int j = 0; j < h2::words(T); ++j) r.w[n][j] = r.w[n + 1][j];
    r.p[0] = __funnelshift_r(r.p[0], r.p[1], 16);
    r.p[1] >>= 16;
    r.q >>= 8;
}

// ---------------------------------------------------------------- the product
// Y[r][m] = sum_k W_e[m][k] x[xrow[r]][k] for the rows r of a tile: 256 threads, each an 8 x 8 tile of outputs in registers; 256 weight rows x 64 token
// rows a block.  All threads stage the same amount, stage by stage of 32 k in two buffers: the next stage is loaded while the current one is multiplied.
// The FP32 sums are kept in units of the activation scale of the current 256 values (a power of two) and rescaled where it changes (exact).
// WIN: the weights come NL slices at a time (h2_load4).
template <int T, bool WIN>
__global__ void __launch_bounds__(256, 1) h2_gemm_kernel(const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, const __half* __restrict__ Xh,
                                                         const float* __restrict__ sinv, const int32_t* __restrict__ xrow, float* __restrict__ Y, int ldy,
                                                         h2::Tiles tiles) {
    constexpr int FL = h2::flush_k(T), BM = h2::kTileRows, BT = h2::kTileTokens, RM = 8, RT = 8, NTX = BT / RT, NTY = BM / RM;
    constexpr int RB = 72;                                   // a stage row: 32 FP16 values, then two floats (the scales of a weight row; -, the activation's 2^-s)
    constexpr int XO = BM * RB, SB = (BM + BT) * RB;
    static_assert(2 * SB + h2_tab_words<T>() * 4 <= 48 * 1024, "shared memory");
    static_assert(NTX * NTY == 256, "tile");
    int te, tstart, tcnt;
    h2::find_tile(tiles, blockIdx.y, te, tstart, tcnt);
    const int m0 = blockIdx.x * BM;
    __shared__ __align__(16) char sm[2 * SB];
    __shared__ __align__(16) uint32_t tabs[h2_tab_words<T>()];
    const int tid = threadIdx.x;
    const H2Tab tb = h2_tab_load<T>(tabs);
    const int tx = tid % NTX, ty = tid / NTX;
    half2 ah[RM][RT];
    float acc[RM][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) acc[i][j] = 0.f;
    // staging: a weight row per thread; an activation row per 4 threads (token columns past the tile take its first token: their outputs are not stored)
    const uint8_t* wr = W + (size_t) te * eb + (size_t) (m0 + tid) * rb;
    const int xtok = tid / 4, xp = tid % 4;
    const int xi = tstart + (xtok < tcnt ? xtok : 0);
    const int64_t xrr = xrow ? xrow[xi] : xi;
    const __half* xsl = Xh + xrr * K + xp * 8;
    const float* sil = sinv + xrr * (K / 256);
    char* const wst = sm + tid * RB;
    char* const xst = sm + XO + xtok * RB + 16 * xp;
    char* const xsd = sm + XO + xtok * RB + 64 + 4 * (xp & 1);
    uint4 xv;
    float xsi = 0.f;
    h2::Raw raw;
    H2Win win;
    auto st16 = [](char* p, const uint4& v) {
        ((uint2*) p)[0] = make_uint2(v.x, v.y);
        ((uint2*) p)[1] = make_uint2(v.z, v.w);
    };
    auto load = [&](int k) {   // what the stage k .. k + 31 needs; no arithmetic on loaded values (it would wait for them)
        xv = __ldg((const uint4*) (xsl + k));
        xsi = __ldg(sil + (k >> 8));
        if constexpr (!WIN) h2::load<T>(wr, k >> 6, (k >> 5) & 1, raw);
    };
    constexpr int NS = WIN ? 2 * NL : 1;                     // stages per weight load
    auto put = [&](int k, int bo) {                          // decoded and stored into the buffer at bo
        const int ph = (k >> 5) & 1;
        if constexpr (WIN) h2::stage<T>(win.w[0], win.p[0] & 0xffffu, win.q, win.d, ph, raw);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            uint4 v0, v1;
            float d;
            h2_dec<T>(raw, ph, hh, v0, v1, d, tb);
            st16(wst + bo + 32 * hh, v0);
            st16(wst + bo + 32 * hh + 16, v1);
            if (FL == 16 || hh == 0) *(float*) (wst + bo + 64 + 4 * hh) = d;
        }
        st16(xst + bo, xv);
        *(float*) (xsd + bo) = xsi;
    };
    load(0);
    if constexpr (WIN) h2_load4<T>(wr, rb, 0, win);
    __syncthreads();                                         // the tables
    if constexpr (WIN) h2_swap<T>(win);
    put(0, 0);
    __syncthreads();
    int sb[RT];                                              // bits of the scale the sums of column j are in
#pragma unroll
    for (int j = 0; j < RT; ++j) sb[j] = 0x3f800000;
    auto loop = [&](auto rte) {                              // RTE: token columns per thread that are computed (the others hold no tokens)
        constexpr int RTE = decltype(rte)::value;
        int bo = 0, k = 0;
        do {
#pragma unroll
            for (int part = WIN ? 0 : 1; part < 2; ++part) {   // the window's stages but the last, then the last one: its own code
                const bool LAST = part == 1;
                int z = LAST ? 1 : NS - 1;
                do {
                    if ((k & 255) == 0)
#pragma unroll
                        for (int j = 0; j < RTE; ++j) {
                            const int nb = __float_as_int(*(const float*) (sm + bo + XO + 68 + RB * (tx + NTX * j)));
                            const float f = __int_as_float(sb[j] - nb + 0x3f800000);   // old scale / new scale, both powers of two
                            sb[j] = nb;
#pragma unroll
                            for (int i = 0; i < RM; ++i) acc[i][j] *= f;
                        }
                    const int kn = k + 32 < K ? k + 32 : 0;
                    load(kn);
                    if (WIN && LAST) h2_load4<T>(wr, rb, kn >> 6, win);   // every slice is decoded by now
                    const char *xb = sm + XO + RB * tx + bo, *wb = sm + RB * ty + bo;
                    uint2 xq[RTE], wq[RM];
                    auto ld = [&](int o) {
#pragma unroll
                        for (int j = 0; j < RTE; ++j) xq[j] = *(const uint2*) (xb + NTX * j * RB + o);
#pragma unroll
                        for (int i = 0; i < RM; ++i) wq[i] = *(const uint2*) (wb + NTY * i * RB + o);
                    };
                    auto flush = [&](int h) {
#pragma unroll
                        for (int i = 0; i < RM; ++i) {
                            const float d = *(const float*) (wb + NTY * i * RB + 64 + 4 * h);
#pragma unroll
                            for (int j = 0; j < RTE; ++j) acc[i][j] = fmaf(d, __low2float(ah[i][j]) + __high2float(ah[i][j]), acc[i][j]);
                        }
                    };
                    auto step = [&](auto gc) {               // 4 k (two k pairs); FIRST opens a flush period
                        constexpr int g = decltype(gc)::value;
                        constexpr bool FIRST = g == 0 || (FL == 16 && g == 4);
#pragma unroll
                        for (int i = 0; i < RM; ++i)
#pragma unroll
                            for (int j = 0; j < RTE; ++j) {
                                const half2 w = h2_as(wq[i].x), x = h2_as(xq[j].x);
                                ah[i][j] = FIRST ? __hmul2(w, x) : __hfma2(w, x, ah[i][j]);
                            }
                        uint32_t xy[RTE], wy[RM];
#pragma unroll
                        for (int j = 0; j < RTE; ++j) xy[j] = xq[j].y;
#pragma unroll
                        for (int i = 0; i < RM; ++i) wy[i] = wq[i].y;
                        if (g < 7) ld(8 * g + 8);
#pragma unroll
                        for (int i = 0; i < RM; ++i)
#pragma unroll
                            for (int j = 0; j < RTE; ++j) ah[i][j] = __hfma2(h2_as(wy[i]), h2_as(xy[j]), ah[i][j]);
                        if (FL == 16 && g == 3) flush(0);
                    };
                    ld(0);
                    step(std::integral_constant<int, 0>{});
                    step(std::integral_constant<int, 1>{});
                    step(std::integral_constant<int, 2>{});
                    step(std::integral_constant<int, 3>{});
                    step(std::integral_constant<int, 4>{});
                    step(std::integral_constant<int, 5>{});
                    step(std::integral_constant<int, 6>{});
                    step(std::integral_constant<int, 7>{});
                    flush(FL == 16 ? 1 : 0);
                    bo = SB - bo;
                    if (WIN && !LAST && (kn & 63) == 0) h2_next<T>(win);
                    if constexpr (WIN)
                        if (LAST) h2_swap<T>(win);
                    put(kn, bo);
                    __syncthreads();
                    k += 32;
                } while (--z);
            }
        } while (k < K);
    };
    if (tcnt <= 2 * NTX) loop(std::integral_constant<int, 2>{});
    else if (tcnt <= 3 * NTX) loop(std::integral_constant<int, 3>{});
    else if (tcnt <= 4 * NTX) loop(std::integral_constant<int, 4>{});
    else if (tcnt <= 5 * NTX) loop(std::integral_constant<int, 5>{});
    else if (tcnt <= 6 * NTX) loop(std::integral_constant<int, 6>{});
    else if (tcnt <= 7 * NTX) loop(std::integral_constant<int, 7>{});
    else loop(std::integral_constant<int, 8>{});
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int i = 0; i < RM; ++i) acc[i][j] *= __int_as_float(sb[j]);
    // the outputs through the stage buffers, 32 token rows at a time, 4 weight rows per store
    constexpr int SROW = BM + 4, CT = 32, RC = CT / NTX;
    static_assert((size_t) CT * SROW * 4 <= sizeof(sm), "output staging");
    float* const S = (float*) sm;
#pragma unroll
    for (int c = 0; c < BT / CT; ++c) {
        if (c * CT >= tcnt) break;
#pragma unroll
        for (int j = 0; j < RC; ++j)
#pragma unroll
            for (int i = 0; i < RM; ++i) S[(tx + NTX * j) * SROW + ty + NTY * i] = acc[i][c * RC + j];
        __syncthreads();
        for (int idx = tid; idx < CT * BM / 4; idx += 256) {
            const int t = idx / (BM / 4), r = 4 * (idx % (BM / 4)), tk = c * CT + t;
            if (tk < tcnt) *(float4*) (Y + (size_t) (tstart + tk) * ldy + m0 + r) = *(const float4*) (S + t * SROW + r);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- launches
bool h2_pack(int type, const H2PackArgs& a, cudaStream_t s) {
    const unsigned blocks = (unsigned) (((int64_t) a.rows * a.slices * a.n + 255) / 256);
    switch (type) {
        case 16: h2_pack_kernel<16><<<blocks, 256, 0, s>>>(a); break;
        case 17: h2_pack_kernel<17><<<blocks, 256, 0, s>>>(a); break;
        case 18: h2_pack_kernel<18><<<blocks, 256, 0, s>>>(a); break;
        case 21: h2_pack_kernel<21><<<blocks, 256, 0, s>>>(a); break;
        case 22: h2_pack_kernel<22><<<blocks, 256, 0, s>>>(a); break;
        default: return false;
    }
    return true;
}
template <int T>
void h2_gemm_t(const uint8_t* W, size_t eb, int M, int K, const uint16_t* xh, const float* sinv, const int32_t* xrow, float* Y, const h2::Tiles& t, int ntiles,
               cudaStream_t s) {
    const dim3 grid((unsigned) (M / h2::kTileRows), (unsigned) ntiles);
    const size_t rb = h2::row_bytes(T, K);
    if constexpr (T == 18 || T == 21 || T == 22)
        if (K >= 2048) {
            h2_gemm_kernel<T, true><<<grid, 256, 0, s>>>(W, rb, eb, K, (const __half*) xh, sinv, xrow, Y, M, t);
            return;
        }
    h2_gemm_kernel<T, false><<<grid, 256, 0, s>>>(W, rb, eb, K, (const __half*) xh, sinv, xrow, Y, M, t);
}
bool h2_gemm(int type, const uint8_t* W, size_t eb, int M, int K, const uint16_t* xh, const float* sinv, const int32_t* xrow, float* Y, const h2::Tiles& t,
             int ntiles, cudaStream_t s) {
    switch (type) {
        case 16: h2_gemm_t<16>(W, eb, M, K, xh, sinv, xrow, Y, t, ntiles, s); break;
        case 17: h2_gemm_t<17>(W, eb, M, K, xh, sinv, xrow, Y, t, ntiles, s); break;
        case 18: h2_gemm_t<18>(W, eb, M, K, xh, sinv, xrow, Y, t, ntiles, s); break;
        case 21: h2_gemm_t<21>(W, eb, M, K, xh, sinv, xrow, Y, t, ntiles, s); break;
        case 22: h2_gemm_t<22>(W, eb, M, K, xh, sinv, xrow, Y, t, ntiles, s); break;
        default: return false;
    }
    return true;
}
size_t gu_bytes(const H2ExpertLayout& L) { return (size_t) (2 * L.n_ff) * h2::row_bytes(L.gu_type, L.n_embd); }
size_t d_bytes(const H2ExpertLayout& L) { return (size_t) L.n_embd * h2::row_bytes(L.d_type, L.n_ff); }
}  // namespace

bool h2_expert_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_H2_SM60");
        if (v == nullptr || v[0] != '1' || v[1] != '\0') return false;
        int n = 0;
        bool all = cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
        for (int d = 0; all && d < n; ++d) {
            int major = 0, minor = 0;
            all = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && major == 6 && minor == 0;
        }
        (void) cudaGetLastError();
        std::fprintf(stderr, all ? "strata prefill: prompt experts on the half2 tiles where the layer's formats allow it (STRATA_PF_H2_SM60=1)\n"
                                 : "strata prefill: STRATA_PF_H2_SM60=1 ignored: it needs Tesla P100 cards only (compute capability 6.0)\n");
        return all;
    }();
    return on;
}

bool h2_expert_takes(const H2ExpertLayout& L) {
    return h2::type_ok(L.gu_type) && h2::type_ok(L.d_type) && L.n_embd > 0 && L.n_ff > 0 && L.n_embd % 512 == 0 && L.n_ff % 512 == 0 &&
           L.gu_row == h2::row_bytes(L.gu_type, L.n_embd) && L.d_row == h2::row_bytes(L.d_type, L.n_ff) && L.up_off % 2 == 0 && L.down_off % 2 == 0 &&
           L.up_off >= (size_t) L.n_ff * L.gu_row && L.down_off >= L.up_off + (size_t) L.n_ff * L.gu_row;
}

size_t h2_expert_pack_bytes(const H2ExpertLayout& L) { return h2_expert_takes(L) ? (size_t) kGroupMax * (gu_bytes(L) + d_bytes(L)) : 0; }

void h2_scale_rows(const uint16_t* x, int64_t rows, int64_t K, uint16_t* xh, float* sinv, void* stream) {
    if (rows <= 0) return;
    h2_scale_kernel<false><<<(unsigned) ((rows * (K / 256) + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, rows, (int) K, (__half*) xh, sinv);
}

bool h2_expert_group(const H2ExpertLayout& L, const H2ExpertGroup& g, const uint16_t* xh, const float* xsinv, const int32_t* src, uint8_t* pack, float* gu,
                     uint16_t* hh, float* hsinv, float* dm, void* stream) {
    if (g.n <= 0 || g.n > kGroupMax || pack == nullptr || !h2_expert_takes(L)) return false;
    h2::Tiles t;
    const int nt = h2::make_tiles(t, g.start, g.cnt, g.n);
    if (nt <= 0 || nt > 65535) return false;
    int64_t r0 = g.start[0], r1 = r0;
    for (int i = 0; i < g.n; ++i) {
        if (g.cnt[i] <= 0) return false;
        r0 = g.start[i] < r0 ? g.start[i] : r0;
        const int64_t e = (int64_t) g.start[i] + g.cnt[i];
        r1 = e > r1 ? e : r1;
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int N = (int) L.n_embd, F = (int) L.n_ff;
    const size_t gb = gu_bytes(L), db = d_bytes(L);
    uint8_t* const pd = pack + (size_t) kGroupMax * gb;
    H2PackArgs a{};
    for (int i = 0; i < g.n; ++i) a.blob[i] = g.blob[i];
    a.n = g.n;
    a.dst = pack, a.stride = gb, a.off0 = 0, a.off1 = L.up_off, a.rb = L.gu_row, a.rows = 2 * F, a.r1 = F, a.slices = N / 64;
    if (!h2_pack(L.gu_type, a, s)) return false;
    a.dst = pd, a.stride = db, a.off0 = a.off1 = L.down_off, a.rb = L.d_row, a.rows = a.r1 = N, a.slices = F / 64;
    if (!h2_pack(L.d_type, a, s)) return false;
    if (!h2_gemm(L.gu_type, pack, gb, 2 * F, N, xh, xsinv, src, gu, t, nt, s)) return false;
    const int64_t nb = F / 256;
    h2_scale_kernel<true><<<(unsigned) (((r1 - r0) * nb + 7) / 8), 256, 0, s>>>(gu + r0 * 2 * F, r1 - r0, F, (__half*) hh + r0 * F, hsinv + r0 * nb);
    if (!h2_gemm(L.d_type, pd, db, N, F, hh, hsinv, nullptr, dm, t, nt, s)) return false;
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels

// ---- Project Neo's license
// MIT License
//
// Copyright (c) 2026 JahadTK
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
