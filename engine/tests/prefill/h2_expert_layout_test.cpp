// tests/prefill/h2_expert_layout_test.cpp - the CPU half of the P100's half2 prompt experts (h2_expert_layout.hpp): no GPU, no model.
//
// 1. layout: random GGUF rows, lane-sliced by pack_slice and read back both ways the kernel reads them (load: a stage; stage: a slice's words), give
//    the values of ggml's own dequantizer, bit for bit.
// 2. arithmetic: the kernel's product of a row and a scaled activation row in real FP16 (_Float16, rounded at each step), with the worst case of the
//    bound, against a double sum.  3. the tile table: every row of every expert once.
#include "strata/kernels/h2_expert_layout.hpp"

#include "ggml.h"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace h2 = strata::kernels::h2;
namespace {
int fails = 0;
void expect(bool ok, const char* what, int a = 0, int b = 0) {
    if (!ok && ++fails <= 20) std::fprintf(stderr, "FAIL: %s (%d, %d)\n", what, a, b);
}
float half_to_float(uint32_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (1024 + m), e - 25);
    return h & 0x8000u ? -v : v;
}
std::mt19937 rng(7);
std::vector<uint8_t> random_row(int t, int K) {
    std::vector<uint8_t> w(h2::row_bytes(t, K));
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t o = 0; o < w.size(); o += h2::sb_bytes(t)) {
        const uint16_t d = (uint16_t) (((rng() & 1) << 15) | ((2 + rng() % 7) << 10) | (rng() & 1023));
        std::memcpy(&w[o], &d, 2);
    }
    return w;
}
// the stage's 32 integers and the two scales, through the kernel's field extraction
template <int T>
void decode(const h2::Raw& r, int ph, int* q, float* d) {
    for (int hh = 0; hh < 2; ++hh) {
        d[hh] = h2::scale<T>(r, ph, hh, half_to_float(r.d));
        for (int e = 0; e < 2; ++e) {
            uint32_t ix, sg;
            h2::group<T>(r, ph, hh, e, ix, sg);
            int* o = q + 16 * hh + 8 * e;
            uint32_t g[2];
            if constexpr (T == 18) g[0] = iq3xxs_grid[ix & 255], g[1] = iq3xxs_grid[ix >> 8];
            else if constexpr (T == 21) g[0] = iq3s_grid[ix & 511], g[1] = iq3s_grid[ix >> 9];
            else {
                const uint64_t v = T == 16 ? iq2xxs_grid[ix] : T == 17 ? iq2xs_grid[ix] : iq2s_grid[ix];
                g[0] = (uint32_t) v, g[1] = (uint32_t) (v >> 32);
            }
            if constexpr (T == 16 || T == 17 || T == 18) sg = ksigns_iq2xs[sg];
            for (int k = 0; k < 8; ++k) {
                const int a = (g[k / 4] >> (8 * (k % 4))) & 255;
                const bool neg = T == 21 ? ((sg << (k / 4)) >> (8 * (k % 4) + 7)) & 1u : (sg >> k) & 1u;
                o[k] = neg ? -a : a;
            }
        }
    }
}
template <int T>
void layout(int K) {
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) T);
    expect(tr->type_size == h2::sb_bytes(T) && tr->blck_size == 256, "block size", T);
    for (int rep = 0; rep < 40; ++rep) {
        const std::vector<uint8_t> src = random_row(T, K);
        std::vector<uint8_t> dst(src.size() + 8, 0xA5);
        for (int i = 0; i < K / 64; ++i) h2::pack_slice<T>(src.data(), dst.data(), i);
        for (int i = 0; i < 8; ++i) expect(dst[src.size() + i] == 0xA5, "write past the row", T, i);
        std::vector<float> ref(K);
        tr->to_float(src.data(), ref.data(), K);
        for (int i = 0; i < K / 64; ++i) {
            const uint8_t* c = dst.data() + (size_t) (i / 8) * h2::chunk_bytes(T);
            const int l = i % 8;
            uint32_t w[6] = {}, p = 0, sc = 0;
            for (int j = 0; j < h2::words(T); ++j) w[j] = h2::ldw(c + 4 * (8 * j + l));
            if (T == 17) p = h2::ldh(c + 128 + 2 * l);
            if (T == 21) p = h2::ldh(c + 192 + 2 * l), sc = c[208 + l];
            for (int ph = 0; ph < 2; ++ph) {
                h2::Raw a, b;
                h2::load<T>(dst.data(), i, ph, a);
                h2::stage<T>(w, p, sc, h2::ldh(c + h2::d_off(T) + 2 * (l / 4)), ph, b);
                for (const h2::Raw* r : {&a, &b}) {
                    int q[32];
                    float d[2];
                    decode<T>(*r, ph, q, d);
                    for (int k = 0; k < 32; ++k) {
                        const float v = d[k / 16] * (float) q[k], x = ref[(size_t) i * 64 + ph * 32 + k];
                        expect(std::memcmp(&v, &x, 4) == 0, r == &a ? "load: value" : "stage: value", T, i * 64 + ph * 32 + k);
                    }
                    if (h2::flush_k(T) == 32) expect(d[0] == d[1], "one scale per 32 values", T, i);
                }
            }
        }
    }
}
#if defined(__FLT16_MANT_DIG__)
template <int T>
void product(int K, bool worst) {
    const std::vector<uint8_t> src = random_row(T, K);
    std::vector<uint8_t> row(src.size());
    for (int i = 0; i < K / 64; ++i) h2::pack_slice<T>(src.data(), row.data(), i);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(K);
    for (int k = 0; k < K; ++k) x[k] = nd(rng) * std::ldexp(1.f, (k / 256 * 5) % 23 - 11);
    if (worst)   // every product as large as it gets, all of one sign
        for (int k = 0; k < K; ++k) {
            int q[32]; float d[2]; h2::Raw r;
            h2::load<T>(row.data(), k / 64, (k / 32) & 1, r);
            decode<T>(r, (k / 32) & 1, q, d);
            x[k] = q[k % 32] < 0 ? -0.99999f : 0.99999f;
        }
    float acc = 0.f, sb = 1.f;
    double ref = 0, mag = 0, peak = 0;
    for (int b = 0; b < K / 256; ++b) {
        float mx = 0.f;
        for (int k = 0; k < 256; ++k) mx = std::max(mx, std::fabs(x[b * 256 + k]));
        int ex = 4;
        std::frexp(mx, &ex);
        const int s = h2::scale_exp(ex);
        const float sc = std::ldexp(1.f, s), sinv = std::ldexp(1.f, -s);
        expect(mx * sc >= 8.f && mx * sc < 16.f, "activation scale", T, b);
        acc *= sb / sinv;
        sb = sinv;
        for (int st = 0; st < 8; ++st) {
            int q[32]; float d[2]; h2::Raw r;
            h2::load<T>(row.data(), b * 4 + st / 2, st & 1, r);
            decode<T>(r, st & 1, q, d);
            const int FL = h2::flush_k(T);
            for (int k0 = 0; k0 < 32; k0 += FL) {
                _Float16 h[2] = {0, 0};
                for (int k = k0; k < k0 + FL; ++k) {
                    const float xv = x[b * 256 + st * 32 + k];
                    // (exact in double, one rounding to FP16: HFMA2)
                    h[k & 1] = (_Float16) ((double) q[k] * (double) (_Float16) (xv * sc) + (double) h[k & 1]);
                    peak = std::max(peak, std::fabs((double) h[k & 1]));
                    const double p = (double) d[k / 16] * q[k] * (double) xv;
                    ref += p;
                    mag += std::fabs(p);
                }
                acc = std::fma(d[k0 / 16], (float) h[0] + (float) h[1], acc);
            }
        }
    }
    acc *= sb;
    expect(peak < 16 * 62 * 16.01, "FP16 partial sum bound", T, (int) peak);
    expect(std::fabs((double) acc - ref) <= 1.5e-3 * mag, "product", T, K);
}
#endif
void tiles() {
    for (int rep = 0; rep < 200; ++rep) {
        const int n = 1 + (int) (rng() % h2::kGroupMax);
        int32_t start[h2::kGroupMax], cnt[h2::kGroupMax];
        int at = (int) (rng() % 100);
        for (int i = 0; i < n; ++i) {
            at += (int) (rng() % 3) * 5;   // gaps: the few-row experts that run elsewhere
            start[i] = at;
            cnt[i] = 1 + (int) (rng() % (rep % 4 == 0 ? 700 : 70));
            at += cnt[i];
        }
        h2::Tiles t;
        const int nt = h2::make_tiles(t, start, cnt, n);
        std::vector<int> owner(at, -1);
        for (int x = 0; x < nt; ++x) {
            int e, s, c;
            h2::find_tile(t, x, e, s, c);
            expect(c >= 1 && c <= h2::kTileTokens, "tile size", x, c);
            for (int r = s; r < s + c; ++r) {
                expect(r >= start[e] && r < start[e] + cnt[e] && owner[r] == -1, "tile rows", x, r);
                owner[r] = e;
            }
        }
        int total = 0, have = 0;
        for (int i = 0; i < n; ++i) total += cnt[i];
        for (int o : owner) have += o >= 0;
        expect(total == have, "every row once", total, have);
    }
}
template <int T>
void all() {
    layout<T>(512);
    layout<T>(2048);
#if defined(__FLT16_MANT_DIG__)
    for (int i = 0; i < 50; ++i) product<T>(i & 1 ? 2048 : 512, i % 5 == 0);
#endif
}
}  // namespace
int main() {
    all<16>(); all<17>(); all<18>(); all<21>(); all<22>();
    tiles();
#if !defined(__FLT16_MANT_DIG__)
    std::printf("(no _Float16 in this compiler: the FP16 products were not checked)\n");
#endif
    std::printf("h2_expert_layout_test: %s (%d failures)\n", fails ? "FAILED" : "ok", fails);
    return fails != 0;
}
