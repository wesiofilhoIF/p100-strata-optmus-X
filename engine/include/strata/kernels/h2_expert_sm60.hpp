// include/strata/kernels/h2_expert_sm60.hpp - the prompt's routed experts as half2 (FP16 multiply-add) tiles on a Tesla P100.
//
// STRATA_PF_H2_SM60=1 (opt-in; unset or 0: nothing changes).  The P100's default prompt path dequantizes every routed expert to an FP16 matrix in
// global memory and runs one cuBLAS GEMM per expert and product.  Here up to 16 experts run as one launch per product, the weights decoded into
// shared memory stage by stage.  Derived from Project Neo's k_gemmC (MIT, see h2_expert_sm60.cu).
// The expert blobs are read where they are and stay GGUF: the lane-sliced copy Neo makes at load is made here per group, in a scratch.
// CUDA sm_60 builds only (STRATA_EXPERIMENTAL_SM60); the other builds get the inline stubs below.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)
#define STRATA_H2_EXPERT_BUILT 1
#else
#define STRATA_H2_EXPERT_BUILT 0
#endif

namespace strata::kernels {

constexpr int kH2GroupMax = 16;

struct H2ExpertLayout {
    int gu_type = 0, d_type = 0;                                    ///< ggml types of gate/up and of down
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0, up_off = 0, down_off = 0;         ///< the GGUF blob: gate rows at 0, up rows at up_off, down rows at down_off
};
/// experts [0, n) of a launch: blob on the device, first row and number of rows (>= 1) in the layer's row order
struct H2ExpertGroup {
    const uint8_t* blob[kH2GroupMax] = {};
    int32_t start[kH2GroupMax] = {}, cnt[kH2GroupMax] = {};
    int n = 0;
    void add(const uint8_t* b, int32_t s, int32_t c) { blob[n] = b; start[n] = s; cnt[n] = c; ++n; }
};

#if STRATA_H2_EXPERT_BUILT
/// STRATA_PF_H2_SM60=1 and every CUDA device is compute capability 6.0 (asked once)
bool h2_expert_on();
/// the kernels have this pair and shape
bool h2_expert_takes(const H2ExpertLayout& L);
/// bytes of the group scratch (kH2GroupMax lane-sliced experts)
size_t h2_expert_pack_bytes(const H2ExpertLayout& L);
/// FP16 rows x [rows][K] -> xh = x 2^s per 256 values (the largest in [8, 16)) and sinv [rows][K / 256] = 2^-s
void h2_scale_rows(const uint16_t* x, int64_t rows, int64_t K, uint16_t* xh, float* sinv, void* stream);
/// dm[r] for every row r of the group: down(silu(gate x) * up x), x = the scaled token row src[r] of xh / xsinv.
/// gu [.][2 n_ff], hh [.][n_ff], hsinv [.][n_ff / 256], dm [.][n_embd]: indexed by the layer's row; the rows between the group's first and last are written in gu / hh / hsinv.
bool h2_expert_group(const H2ExpertLayout& L, const H2ExpertGroup& g, const uint16_t* xh, const float* xsinv, const int32_t* src, uint8_t* pack,
                     float* gu, uint16_t* hh, float* hsinv, float* dm, void* stream);
#else
inline bool h2_expert_on() { return false; }
inline bool h2_expert_takes(const H2ExpertLayout&) { return false; }
inline size_t h2_expert_pack_bytes(const H2ExpertLayout&) { return 0; }
inline void h2_scale_rows(const uint16_t*, int64_t, int64_t, uint16_t*, float*, void*) {}
inline bool h2_expert_group(const H2ExpertLayout&, const H2ExpertGroup&, const uint16_t*, const float*, const int32_t*, uint8_t*, float*, uint16_t*, float*,
                            float*, void*) { return false; }
#endif

}  // namespace strata::kernels
