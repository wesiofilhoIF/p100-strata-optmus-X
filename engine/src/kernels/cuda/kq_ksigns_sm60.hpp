// src/kernels/cuda/kq_ksigns_sm60.hpp - the IQ "ksigns" sign masks as a 256-word table (STRATA_IQ_SM60_SMEM_SIGNS).
//
// IQ2_XXS / IQ2_XS / IQ3_XXS pack the signs of 8 weights in a 7-bit field; the 8th sign is the parity of the other
// seven (ggml's ksigns_iq2xs).  The stock decode (kq_expert_sm60.cuh IqBlkHdr::decode_quad) does
//     s  = unpack_ksigns(uint8_t(field))            // popc parity into bit 7, then s * 0x01010101
//     m0 = __vcmpne4(s & 0x08040201, 0)             // 0xFF in byte k where sign k (k = 0..3) is set
//     m1 = __vcmpne4(s & 0x80402010, 0)             // same for signs 4..7
//     g' = __vsub4(g ^ m, m)                        // negate the selected bytes of a grid word
// and every step is emulated on sm_60 (no byte-SIMD compare/subtract).  The masks depend only on the 7 bits, so a
// 256-word table (m0 for the 128 fields, then m1) replaces the chain with two shared-memory loads, and because no
// byte of the IQ grids is 0 (IQ3_XXS bytes are >= 4), (g ^ 0xFF) + 1 cannot carry: a 32-bit add replaces __vsub4.
// The garbage bit 7 that uint8_t(field) keeps in the stock code does not reach the result (the parity XOR cancels
// it), so indexing with field & 0x7F is exact.  Checked exhaustively on the host by tests/clean_p2/ksigns_lut_sm60_test.cpp.
//
// Idea: shinbunbun/llama-cpp-p100-patches, patch 30 "mmvq-ksigns-smem" (MIT); re-derived here, no code copied.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define KQEXP60_KSIGNS_HD __host__ __device__ __forceinline__
#else
#define KQEXP60_KSIGNS_HD inline
#endif

namespace kqexp60 {

constexpr int KSIGNS_LUT_WORDS = 256;   // 1 KiB: [0, 128) = signs 0..3 of each 7-bit field, [128, 256) = signs 4..7

// The 8-bit sign byte of a 7-bit field: the field plus its parity in bit 7.
KQEXP60_KSIGNS_HD uint32_t ksigns_byte(uint32_t field7) {
    uint32_t p = field7 & 0x7Fu;
    p ^= p >> 4;
    p ^= p >> 2;
    p ^= p >> 1;
    return (field7 & 0x7Fu) | ((p & 1u) << 7);
}

// Word w of the table: 0xFF in byte k where sign (k + 4 * (w >> 7)) of field (w & 0x7F) is set, 0x00 elsewhere.
KQEXP60_KSIGNS_HD uint32_t ksigns_lut_word(uint32_t w) {
    const uint32_t s = ksigns_byte(w & 0x7Fu) >> (4u * ((w >> 7) & 1u));
    uint32_t m = 0;
    for (uint32_t k = 0; k < 4; ++k) m |= ((s >> k) & 1u) ? (0xFFu << (8u * k)) : 0u;
    return m;
}

// Negates the bytes of grid word g selected by mask m (bytes 0x00 / 0xFF). Exact only when no byte of g is 0.
KQEXP60_KSIGNS_HD uint32_t ksigns_apply(uint32_t g, uint32_t m) {
    return (g ^ m) + (m & 0x01010101u);
}

}  // namespace kqexp60

#undef KQEXP60_KSIGNS_HD
