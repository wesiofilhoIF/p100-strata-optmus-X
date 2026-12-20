// STRATA_IQ_SM60_SMEM_SIGNS (src/kernels/cuda/kq_ksigns_sm60.hpp): the 256-word ksigns mask table and the add that
// replaces __vsub4, against a host emulation of the stock sm_60 chain (unpack_ksigns + __vcmpne4 + __vsub4, as in
// kq_expert_sm60.cuh IqBlkHdr::decode_quad), on every sign byte (all 256: the 128 fields x the garbage bit 7 that
// uint8_t(aux32 >> 7i) keeps) and every grid word of IQ3_XXS, both halves.  CPU only, no GPU, no model.
// Also checks the precondition of the add (no zero byte in the grid) on the IQ2_XXS / IQ2_XS grids, which the flag
// does not cover yet, so a later extension starts from a checked fact.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "kq_ksigns_sm60.hpp"

#include <cstdint>
#include <cstdio>

namespace {

int popcnt(uint32_t x) { int n = 0; for (; x; x &= x - 1) ++n; return n; }   // portable: MSVC has no __builtin_popcount

// iq_kernels.cu unpack_ksigns
uint32_t ref_unpack_ksigns(uint8_t v) {
    const uint32_t p = uint32_t(popcnt(v)) & 1u;
    const uint32_t s = uint32_t(v) ^ (p << 7);
    return s * 0x01010101u;
}
// __vcmpne4(a, 0): 0xFF in each byte of a that is not 0
uint32_t ref_vcmpne4_0(uint32_t a) {
    uint32_t r = 0;
    for (int k = 0; k < 4; ++k) r |= ((a >> (8 * k)) & 0xFFu) ? (0xFFu << (8 * k)) : 0u;
    return r;
}
// __vsub4(a, b): per-byte subtraction modulo 256
uint32_t ref_vsub4(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int k = 0; k < 4; ++k) r |= (((a >> (8 * k)) - (b >> (8 * k))) & 0xFFu) << (8 * k);
    return r;
}
uint32_t ref_apply(uint32_t g, uint8_t sign_byte, bool hi) {
    const uint32_t s = ref_unpack_ksigns(sign_byte);
    const uint32_t m = ref_vcmpne4_0(s & (hi ? 0x80402010u : 0x08040201u));
    return ref_vsub4(g ^ m, m);
}
bool has_zero_byte(uint32_t w) { return ((w - 0x01010101u) & ~w & 0x80808080u) != 0; }

}  // namespace

int main() {
    uint64_t cases = 0, bad = 0;

    // 1) the table against the stock masks, for every sign byte (bit 7 = garbage, ignored by the table index)
    uint32_t lut[kqexp60::KSIGNS_LUT_WORDS];
    for (int w = 0; w < kqexp60::KSIGNS_LUT_WORDS; ++w) lut[w] = kqexp60::ksigns_lut_word(uint32_t(w));
    for (uint32_t v = 0; v < 256; ++v) {
        const uint32_t s = ref_unpack_ksigns(uint8_t(v));
        const uint32_t m0 = ref_vcmpne4_0(s & 0x08040201u), m1 = ref_vcmpne4_0(s & 0x80402010u);
        cases += 2;
        if (lut[v & 0x7Fu] != m0 || lut[128 + (v & 0x7Fu)] != m1) {
            if (bad < 8) std::fprintf(stderr, "mask mismatch v=0x%02x lut=%08x/%08x ref=%08x/%08x\n", v, lut[v & 0x7Fu],
                                      lut[128 + (v & 0x7Fu)], m0, m1);
            ++bad;
        }
    }
    // the 8th sign is the parity of the 7: every field has an even number of set signs
    for (uint32_t f = 0; f < 128; ++f) {
        ++cases;
        const int n = popcnt(lut[f] & 0x01010101u) + popcnt(lut[128 + f] & 0x01010101u);
        if (n & 1) ++bad;
    }

    // 2) the add path against __vsub4, every IQ3_XXS grid word x every sign byte x both halves
    for (int i = 0; i < 256; ++i) {
        const uint32_t g = iq3xxs_grid[i];
        if (has_zero_byte(g)) {
            std::fprintf(stderr, "iq3xxs_grid[%d] = %08x has a zero byte: the add path would carry\n", i, g);
            ++bad;
        }
        for (uint32_t v = 0; v < 256; ++v)
            for (int hi = 0; hi < 2; ++hi) {
                ++cases;
                const uint32_t got = kqexp60::ksigns_apply(g, lut[(hi ? 128 : 0) + (v & 0x7Fu)]);
                const uint32_t want = ref_apply(g, uint8_t(v), hi != 0);
                if (got != want) {
                    if (bad < 8) std::fprintf(stderr, "apply mismatch grid[%d]=%08x v=0x%02x hi=%d got=%08x want=%08x\n",
                                              i, g, v, hi, got, want);
                    ++bad;
                }
            }
    }

    // 3) control: on a zero byte the add carries (why the precondition matters), so a broken guard is visible here
    ++cases;
    if (kqexp60::ksigns_apply(0x04040400u, 0x000000FFu) == ref_vsub4(0x04040400u ^ 0xFFu, 0xFFu)) ++bad;

    // 4) the precondition on the grids a later extension would reach (u64 words, both halves)
    for (int i = 0; i < 256; ++i) {
        ++cases;
        const uint64_t w = iq2xxs_grid[i];
        if (has_zero_byte(uint32_t(w)) || has_zero_byte(uint32_t(w >> 32))) ++bad;
    }
    for (int i = 0; i < 512; ++i) {
        ++cases;
        const uint64_t w = iq2xs_grid[i];
        if (has_zero_byte(uint32_t(w)) || has_zero_byte(uint32_t(w >> 32))) ++bad;
    }

    std::printf("ksigns_lut_sm60: %llu cases, %llu mismatches\n", (unsigned long long) cases, (unsigned long long) bad);
    return bad ? 1 : 0;
}
