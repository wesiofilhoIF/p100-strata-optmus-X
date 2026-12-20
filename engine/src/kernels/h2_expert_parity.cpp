// src/kernels/h2_expert_parity.cpp - the P100's half2 prompt experts (STRATA_PF_H2_SM60, h2_expert_group) against a double reference on the weights of
// the FP16 path's own dequantizer.  Synthetic blobs, no model; any CUDA GPU from cc 6.0 runs it, 77 (skipped) without one.
//
// Groups of 16 and of 3 experts with 1 .. 300 rows, gaps between their rows, 2048 x 512: every gate/up x down pair of IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.
#include "strata/kernels/h2_expert_sm60.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template <class T> T* dev(size_t n) { T* p = nullptr; ck(cudaMalloc((void**) &p, n * sizeof(T)), "malloc"); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "read"); return v; }
template <class T> void up(T* p, const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "write"); }

int run(int gt, int dt, const std::vector<int>& cnt, std::mt19937& rng) {
    constexpr int N = 2048, F = 512, T = 400;
    k::H2ExpertLayout L;
    L.gu_type = gt, L.d_type = dt, L.n_embd = N, L.n_ff = F;
    L.gu_row = k::iq_row_bytes(gt, N), L.d_row = k::iq_row_bytes(dt, F);
    L.up_off = F * L.gu_row, L.down_off = 2 * F * L.gu_row;
    const size_t bytes = L.down_off + N * L.d_row, gsb = k::iq_row_bytes(gt, 256), dsb = k::iq_row_bytes(dt, 256);
    if (!k::h2_expert_takes(L)) { std::printf("%d/%d: not taken\n", gt, dt); return 1; }
    const int E = (int) cnt.size();
    std::vector<uint8_t> w(bytes * E);
    for (auto& b : w) b = (uint8_t) rng();
    for (int e = 0; e < E; ++e)
        for (size_t o = 0; o < bytes;) {
            const uint16_t h = (uint16_t) (((rng() & 1) << 15) | ((2 + rng() % 4) << 10) | (rng() & 1023));
            std::memcpy(&w[e * bytes + o], &h, 2);
            o += o < L.down_off ? gsb : dsb;
        }
    uint8_t* dw = dev<uint8_t>(w.size());
    up(dw, w);
    k::H2ExpertGroup g;
    int rows = 3;
    for (int e = 0; e < E; ++e) { g.add(dw + e * bytes, rows, cnt[e]); rows += cnt[e] + (e % 3 == 1 ? 4 : 0); }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x((size_t) T * N);
    for (size_t i = 0; i < x.size(); ++i) { const __half h = __float2half(nd(rng) * std::ldexp(1.f, (int) (i / 256 % 9) - 4)); std::memcpy(&x[i], &h, 2); }
    std::vector<int32_t> src(rows);
    for (auto& s : src) s = (int32_t) (rng() % T);
    uint16_t *dx = dev<uint16_t>(x.size()), *xh = dev<uint16_t>(x.size()), *hh = dev<uint16_t>((size_t) rows * F);
    float *xs = dev<float>(T * N / 256), *hs = dev<float>((size_t) rows * F / 256), *gu = dev<float>((size_t) rows * 2 * F), *dm = dev<float>((size_t) rows * N);
    int32_t* ds = dev<int32_t>(rows);
    uint8_t* pack = dev<uint8_t>(k::h2_expert_pack_bytes(L));
    up(dx, x);
    up(ds, src);
    ck(cudaMemset(dm, 0xff, (size_t) rows * N * 4), "fill");
    k::h2_scale_rows(dx, T, N, xh, xs, nullptr);
    const bool ok = k::h2_expert_group(L, g, xh, xs, ds, pack, gu, hh, hs, dm, nullptr);
    ck(cudaDeviceSynchronize(), "run");
    const std::vector<float> y = down(dm, (size_t) rows * N), gu_h = down(gu, (size_t) rows * 2 * F);
    uint16_t* dq = dev<uint16_t>((size_t) 2 * F * N);
    double worst = 0, scale = 0, gworst = 0, gscale = 0;
    bool finite = true, gaps = true;
    std::vector<char> used(rows, 0);
    auto f = [](uint16_t v) { __half h; std::memcpy(&h, &v, 2); return (double) __half2float(h); };
    for (int e = 0; e < E; ++e) {
        auto deq = [&](int t, size_t off, int64_t n) {
            k::iq_dequant_f16(t, dw + e * bytes + off, n, dq, nullptr);
            ck(cudaDeviceSynchronize(), "dequant");
            const std::vector<uint16_t> q = down(dq, (size_t) n);
            std::vector<double> v(q.size());
            std::transform(q.begin(), q.end(), v.begin(), f);
            return v;
        };
        const std::vector<double> wg = deq(gt, 0, (int64_t) 2 * F * N), wd = deq(dt, L.down_off, (int64_t) N * F);
        for (int r = g.start[e]; r < g.start[e] + g.cnt[e]; r += std::max(1, g.cnt[e] / 5)) {   // some rows of each expert
            used[r] = 1;
            std::vector<double> xv(N), o(2 * F, 0.0);
            for (int c = 0; c < N; ++c) xv[c] = f(x[(size_t) src[r] * N + c]);
            for (int m = 0; m < 2 * F; ++m) {
                for (int c = 0; c < N; ++c) o[m] += wg[(size_t) m * N + c] * xv[c];
                gscale = std::max(gscale, std::fabs(o[m]));
                gworst = std::max(gworst, std::fabs(o[m] - (double) gu_h[(size_t) r * 2 * F + m]));
            }
            for (int m = 0; m < N; ++m) {
                double s = 0;
                for (int c = 0; c < F; ++c) s += wd[(size_t) m * F + c] * (o[c] / (1.0 + std::exp(-o[c])) * o[F + c]);
                const double v = y[(size_t) r * N + m];
                finite = finite && std::isfinite(v);
                scale = std::max(scale, std::fabs(s));
                worst = std::max(worst, std::fabs(s - v));
            }
        }
    }
    std::vector<char> in(rows, 0);
    for (int e = 0; e < E; ++e) std::fill(in.begin() + g.start[e], in.begin() + g.start[e] + g.cnt[e], 1);
    for (int r = 0; r < rows; ++r)   // rows of no expert stay as they were (NaN), every other row is written
        for (int m = 0; m < N; m += 255) gaps = gaps && std::isnan(y[(size_t) r * N + m]) == !in[r];
    const bool good = ok && finite && gaps && gworst <= 2e-3 * gscale && worst <= 4e-3 * scale;
    std::printf("gate/up %2d down %2d, %2d experts, %4d rows: gate/up err %.2e of %.2e, down err %.2e of %.2e%s  %s\n", gt, dt, E, rows, gworst, gscale, worst,
                scale, gaps ? "" : ", rows outside the group changed or rows missing", good ? "ok" : "FAIL");
    for (void* p : std::initializer_list<void*>{dw, dx, xh, hh, xs, hs, gu, dm, ds, pack, dq}) cudaFree(p);
    return good ? 0 : 1;
}
}  // namespace
int main() {
    int n = 0, major = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess || major < 6) {
        std::printf("h2_expert_parity: skipped, no CUDA GPU of compute capability 6.0 or later\n");
        return 77;
    }
    std::mt19937 rng(11);
    int bad = 0;
    for (int gt : {16, 17, 18, 21, 22})
        for (int dt : {16, 17, 18, 21, 22}) {
            bad += run(gt, dt, {1, 13, 16, 17, 24, 25, 33, 41, 49, 57, 63, 64, 65, 128, 200, 300}, rng);
            bad += run(gt, dt, {5, 64, 2}, rng);
        }
    std::printf("h2_expert_parity: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
