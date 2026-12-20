// include/strata/kernels/h2_expert_layout.hpp - the weight layouts, field extraction and tile table of the half2 prompt experts
// (STRATA_PF_H2_SM60, src/kernels/cuda/h2_expert_sm60.cu), as host + device functions so that a CPU test covers them.
//
// Derived from Project Neo (github.com/JahadTK/Project-Neo, engine/src/d2l.cuh, i3l.cuh and gemmc.cuh at aac8a09), Copyright (c) 2026 JahadTK,
// MIT license (the text is at the end of h2_expert_sm60.cu).  Types are named by their ggml ids: 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 21 IQ3_S, 22 IQ2_S.
//
// A row of K values (K a multiple of 512) is cut into slices of 64 values; 8 slices (two super-blocks) form a chunk, and word j of slice l sits at
// chunk + (8 j + l) 4: every field a lane needs is in its own aligned words, and 8 lanes read whole 32-byte sectors.  Same bytes as the GGUF
// blocks, same values:
//   16 (16.5 B a slice): words 0, 2: the 4 grid indices (bytes) of 32 values; words 1, 3: their 4 7-bit sign indices and the 4-bit scale;
//   17 (18.5 B): words 0-3: the 8 u16 (9-bit grid index, 7-bit sign index); then one u16 per slice: the four 4-bit scales of its 16-value groups;
//   22 (20.5 B): words 0-1: the 8 sign bytes; words 2-4: the 8 10-bit grid indices as one bit stream, and in the upper half of word 4 the four scales;
//   18 (24.5 B): words 0-3: the 16 grid indices (bytes); words 4-5: sign indices and scale of each 32 values;
//   21 (27.5 B): words 0-3 and a u16 at 24 L + 2 l: the 16 9-bit grid indices; words 4-5: sign planes (bit 8 k + 7 - t % 8 = sign of value 4 t + k);
//       a byte at 26 L + l: the two 4-bit scales.
// The chunk ends with one u16 per 4 slices: the super-block's fp16 scale.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define STRATA_H2_HD __host__ __device__ __forceinline__
#else
#define STRATA_H2_HD inline
#endif

namespace strata::kernels::h2 {

constexpr int kGroupMax = 16;      ///< experts per launch (the prompt path's group)
constexpr int kTileRows = 256;     ///< weight rows of a block
constexpr int kTileTokens = 64;    ///< token rows of a block

STRATA_H2_HD constexpr bool type_ok(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22; }
STRATA_H2_HD constexpr int sb_bytes(int t) { return t == 16 ? 66 : t == 17 ? 74 : t == 18 ? 98 : t == 21 ? 110 : t == 22 ? 82 : 0; }
STRATA_H2_HD constexpr int chunk_bytes(int t) { return 2 * sb_bytes(t); }
STRATA_H2_HD constexpr int words(int t) { return t == 22 ? 5 : (t == 18 || t == 21) ? 6 : 4; }   ///< 32-bit words of a slice
STRATA_H2_HD constexpr int d_off(int t) { return chunk_bytes(t) - 4; }                           ///< of the chunk's two fp16 scales
/// fp16 products per half accumulator before the flush to fp32: k values per flush period (the scale covers 32 or 16 values)
STRATA_H2_HD constexpr int flush_k(int t) { return (t == 17 || t == 22) ? 16 : 32; }
STRATA_H2_HD constexpr size_t row_bytes(int t, int64_t K) { return (size_t) (K / 256) * (size_t) sb_bytes(t); }

STRATA_H2_HD uint32_t rd16(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
    return *(const uint16_t*) p;
#else
    uint16_t v; std::memcpy(&v, p, 2); return v;
#endif
}
STRATA_H2_HD uint32_t ldw(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
    return __ldg((const uint32_t*) p);
#else
    uint32_t v; std::memcpy(&v, p, 4); return v;
#endif
}
STRATA_H2_HD uint32_t ldh(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
    return __ldg((const uint16_t*) p);
#else
    return rd16(p);
#endif
}
STRATA_H2_HD uint32_t ldb(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}
STRATA_H2_HD void wr16(uint8_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    *(uint16_t*) p = (uint16_t) v;
#else
    const uint16_t x = (uint16_t) v; std::memcpy(p, &x, 2);
#endif
}
STRATA_H2_HD void wr32(uint8_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    *(uint32_t*) p = v;
#else
    std::memcpy(p, &v, 4);
#endif
}
/// the 32 bits from bit s (0..31) of the 64-bit value hi:lo
STRATA_H2_HD uint32_t shr64(uint32_t lo, uint32_t hi, int s) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, s);
#else
    return (uint32_t) ((((uint64_t) hi << 32) | lo) >> (s & 31));
#endif
}

/// slice i of a GGUF row `src` (2-byte aligned) into the lane-sliced row `dst` (4-byte aligned)
template <int T>
STRATA_H2_HD void pack_slice(const uint8_t* src, uint8_t* dst, int i) {
    const int g = i % 4, l = i % 8;
    const uint8_t* b = src + (size_t) (i / 4) * sb_bytes(T);
    uint8_t* c = dst + (size_t) (i / 8) * chunk_bytes(T);
    uint32_t w[6] = {0, 0, 0, 0, 0, 0};
    if constexpr (T == 16 || T == 17) {
        const uint8_t* q = b + 2 + 16 * g;
        for (int j = 0; j < 4; ++j) w[j] = rd16(q + 4 * j) | (rd16(q + 4 * j + 2) << 16);
        if constexpr (T == 17) wr16(c + 128 + 2 * l, b[66 + 2 * g] | ((uint32_t) b[67 + 2 * g] << 8));
    } else if constexpr (T == 22) {   // {d, qs[64]: indices then signs, qh[8], scales[8]}
        const uint8_t *qs = b + 2, *qh = b + 66, *sc = b + 74;
        for (int t = 0; t < 8; ++t) {
            const int ib = 2 * g + t / 4, il = t % 4, bit = 10 * t;
            const uint32_t ix = qs[4 * ib + il] | (((uint32_t) qh[ib] << (8 - 2 * il)) & 0x300u);
            w[t / 4] |= (uint32_t) qs[32 + 4 * ib + il] << (8 * il);
            w[2 + bit / 32] |= ix << (bit % 32);
            if (bit % 32 > 22) w[3 + bit / 32] |= ix >> (32 - bit % 32);
        }
        w[4] |= (uint32_t) (sc[2 * g] | ((uint32_t) sc[2 * g + 1] << 8)) << 16;
    } else if constexpr (T == 18) {   // {d, qs[64] indices, 8 x u32 signs and scale}
        const uint8_t *q = b + 2 + 16 * g, *a = b + 66 + 8 * g;
        for (int j = 0; j < 4; ++j) w[j] = rd16(q + 4 * j) | (rd16(q + 4 * j + 2) << 16);
        for (int j = 0; j < 2; ++j) w[4 + j] = rd16(a + 4 * j) | (rd16(a + 4 * j + 2) << 16);
    } else {                          // 21: {d, qs[64], qh[8], signs[32], scales[4]}
        const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74, *scl = b + 106;
        uint32_t st[6] = {0, 0, 0, 0, 0, 0};
        for (int j = 0; j < 16; ++j) {
            const int ib = 2 * g + j / 8, l2 = j % 8, bit = 9 * j;
            const uint32_t ix = qs[8 * ib + l2] | ((((uint32_t) qh[ib] >> l2) & 1u) << 8);
            st[bit / 32] |= ix << (bit % 32);
            if (bit % 32 > 23) st[bit / 32 + 1] |= ix >> (32 - bit % 32);
            for (int k = 0; k < 4; ++k) {
                const uint32_t s = ((uint32_t) sg[4 * ib + l2 / 2] >> ((l2 % 2) * 4 + k)) & 1u;
                w[4 + j / 8] |= s << (8 * k + 7 - j % 8);
            }
        }
        for (int j = 0; j < 4; ++j) w[j] = st[j];
        wr16(c + 24 * 8 + 2 * l, st[4]);
        c[26 * 8 + l] = scl[g];
    }
    for (int j = 0; j < words(T); ++j) wr32(c + 4 * (8 * j + l), w[j]);
    if (g == 0) wr16(c + d_off(T) + 2 * (l / 4), rd16(b));
}

/// what one stage (32 values: half ph of slice i) needs of its row; no arithmetic on loaded values in load()
struct Raw {
    uint32_t x, y, z, w;   // packed indices and signs
    uint32_t s, d;         // scale fields; the super-block's fp16 scale
};
template <int T>
STRATA_H2_HD void load(const uint8_t* row, int i, int ph, Raw& r) {
    const int l = i & 7;
    const uint8_t* c = row + (size_t) (i >> 3) * chunk_bytes(T);
    const uint8_t* wv = c + 4 * l;
    r.z = r.w = r.s = 0;
    if constexpr (T == 22) {
        r.x = ldw(wv + 4 * (16 + 8 * ph));
        r.y = ldw(wv + 4 * (24 + 8 * ph));
        r.z = ldw(wv + 4 * (8 * ph));
        r.s = ldh(wv + 4 * 32 + 2);
    } else {
        r.x = ldw(wv + 4 * (16 * ph));
        r.y = ldw(wv + 4 * (16 * ph + 8));
        if constexpr (T == 18) r.z = ldw(wv + 4 * (32 + 8 * ph));
        if constexpr (T == 17) r.s = ldh(c + 128 + 2 * l);
        if constexpr (T == 21) {
            r.z = ph ? ldh(c + 24 * 8 + 2 * l) : ldh(wv + 4 * 16);
            r.w = ldw(wv + 4 * (32 + 8 * ph));
            r.s = ldb(c + 26 * 8 + l);
        }
    }
    r.d = ldh(c + d_off(T) + 2 * (l >> 2));
}
/// the same from a slice's words w (and, T = 17 / 21, its 16-bit field p and its scale byte q)
template <int T>
STRATA_H2_HD void stage(const uint32_t* w, uint32_t p, uint32_t q, uint32_t d, int ph, Raw& r) {
    r.z = r.w = r.s = 0;
    r.d = d;
    if constexpr (T == 22) {
        r.x = ph ? w[3] : w[2], r.y = ph ? w[4] : w[3], r.z = ph ? w[1] : w[0], r.s = w[4] >> 16;
    } else {
        r.x = ph ? w[2] : w[0], r.y = ph ? w[3] : w[1];
        if constexpr (T == 18) r.z = ph ? w[5] : w[4];
        if constexpr (T == 17) r.s = p;
        if constexpr (T == 21) r.z = ph ? p : w[2], r.w = ph ? w[5] : w[4], r.s = q;
    }
}
/// the scale of values 16 hh .. 16 hh + 15 of the stage, given the super-block's scale as fp32 (dequantize_row_iq*'s expression)
template <int T>
STRATA_H2_HD float scale(const Raw& r, int ph, int hh, float d) {
    if constexpr (T == 21) return d * (float) (1 + 2 * ((r.s >> (4 * ph)) & 0xfu));
    else {
        const uint32_t n = T == 16 ? r.y >> 28 : T == 18 ? r.z >> 28 : (r.s >> (8 * ph + 4 * hh)) & 15u;
        return d * (0.5f + (float) n) * (T == 18 ? 0.5f : 0.25f);
    }
}
/// group e (0, 1) of 8 values of half hh: grid index (T = 18: two byte indices; T = 21: two 9-bit indices) and sign field (16, 17, 18: an index of
/// ksigns_iq2xs; 22: the sign byte; 21: the sign plane shifted so that the sign of value k of the pair's first group is at bit 8 k + 7, of the second at 8 k + 6)
template <int T>
STRATA_H2_HD void group(const Raw& r, int ph, int hh, int e, uint32_t& ix, uint32_t& sg) {
    const int t = 2 * hh + e;
    if constexpr (T == 16) ix = (r.x >> (8 * t)) & 255u, sg = (r.y >> (7 * t)) & 127u;
    else if constexpr (T == 17) {
        const uint32_t w = (hh ? r.y : r.x) >> (16 * e);
        ix = w & 511u, sg = (w >> 9) & 127u;
    } else if constexpr (T == 22) {
        const uint32_t lo = shr64(r.x, r.y, 8 * ph), hi = r.y >> (8 * ph);   // 40 bits
        ix = (t < 3 ? lo >> (10 * t) : shr64(lo, hi, 30)) & 1023u, sg = (r.z >> (8 * t)) & 255u;
    } else if constexpr (T == 18) {
        ix = ((hh ? r.y : r.x) >> (16 * e)) & 0xffffu, sg = (r.z >> (7 * t)) & 127u;
    } else {
        ix = shr64(hh ? r.y : r.x, hh ? r.z : r.y, 8 * ph + 4 * hh + 18 * e) & 0x3ffffu;
        sg = r.w << (4 * hh + 2 * e);
    }
}

/// s with max |x 2^s| in [8, 16) for a block whose largest |x| is f 2^ex, f in [0.5, 1): 16 products of |q| <= 62 (the grids' largest value) times
/// |x| < 16 stay below 16 * 62 * 16 = 15872, far from fp16's 65504
STRATA_H2_HD int scale_exp(int ex) { const int s = 4 - ex; return s > 60 ? 60 : s < -60 ? -60 : s; }

/// the tiles of a group: expert i's rows [start[i], start[i] + cnt[i]) in pieces of kTileTokens; first[i]: its first tile.  Passed by value to the kernel.
struct Tiles {
    int32_t start[kGroupMax], cnt[kGroupMax], first[kGroupMax + 1];
    int32_t n;
};
inline int make_tiles(Tiles& t, const int32_t* start, const int32_t* cnt, int n) {
    std::memset(&t, 0, sizeof t);
    t.n = n;
    for (int i = 0; i < n; ++i) {
        t.start[i] = start[i];
        t.cnt[i] = cnt[i];
        t.first[i + 1] = t.first[i] + (cnt[i] + kTileTokens - 1) / kTileTokens;
    }
    for (int i = n; i < kGroupMax; ++i) t.first[i + 1] = t.first[n];
    return t.first[n];
}
/// tile x: its expert, first row and row count
STRATA_H2_HD void find_tile(const Tiles& t, int x, int& e, int& start, int& cnt) {
    e = 0;
    while (e + 1 < t.n && t.first[e + 1] <= x) ++e;
    const int o = (x - t.first[e]) * kTileTokens, left = t.cnt[e] - o;
    start = t.start[e] + o;
    cnt = left < kTileTokens ? left : kTileTokens;
}

}  // namespace strata::kernels::h2
