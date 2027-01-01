[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](FEATURES.pt-BR.md)

[← Back to the README](../README.md)
# What's inside (vs. upstream Strata v0.2.41)

On Tesla P100 (`sm_60`), the verified stack below is **enabled by default** (`STRATA_SM60_PERF=0` or `STRATA_DEFAULTS=026` disables the table; every individual switch can be overridden with `=0`):

- **IQ2 / IQ3 & K-quant Pascal experts & dense GEMV**
  - `STRATA_IQ_SM60_IMPL=xmad` (default ON on GP100) with optional `STRATA_IQ_SM60_SMEM_GRID` and `STRATA_IQ_SM60_SMEM_SIGNS` (left opt-in; A/B on 16K showed neutral/slower under thermal load)
  - `STRATA_KQ_EXPERT_SM60=1` and `STRATA_KQ_DENSE_SM60=1` (`kq_dense_sm60.cuh`, full-rate 16-bit XMAD for Q4_K/Q5_K/Q6_K/Q4_0/IQ4_XS/IQ4_NL/Q8_0 dense + head)
  - Alternative `HFMA2` gate/up backend from `qr0n/p100-strata` for A/B testing
- **Prefill optimizations**
  - `STRATA_P100_PREFILL_FAST` switches (default ON on GP100; `=0` disables)
  - `STRATA_PF_H2_SM60=1` (opt-in) to run routed prompt experts as `half2` tiles
  - `STRATA_HGEMM_SM60=3` native `HFMA2` dense + split-K MoE HGEMM (`q4_lite` shapes + `bf16` FP16 path)
- **VRAM compaction & zero-doorbell residency**
  - `STRATA_NATIVE_DENSE_ARENA=1` single contiguous dense slab (eliminating 2 MiB CUDA granule fragmentation across 490 dense matrices)
  - `STRATA_ROPE_TABLE_SKIP=1` (-5 to -32 MiB)
  - `STRATA_VERIFY_DEVICE_HITS=1` on-device hit planning with all 10,240 experts resident
- **Attention & QSA**
  - `STRATA_ATTN_SM60_HFMA2=1` and `STRATA_PATTN_SM60=1` for INT8 KV cache decode & prefill
  - `STRATA_SELECT_SIMT=3` / `STRATA_SCORES_DX_HFMA2=1` block scorers for QSA selection
- **Q8_0 & Hyper-Connections (HC)**
  - `STRATA_Q8_INPLACE=1` + `STRATA_Q8_INPLACE_MIN_OUT=128` + `STRATA_Q8_SM60_EXACT=1` (120+ dense Q8_0 matrices packed in-place at +0 MiB VRAM)
  - `STRATA_GR_Q8_SM60=12` — packed-plane `HFMA2` HC kernels (+0 MiB VRAM)
  - `STRATA_Q8_SM60_HFMA2` (opt-in) — FP16 block dots for Q8_0 GEMV
- **Speculative decoding (MTP & DFlash2)**
  - `STRATA_MTP_HC_Q8=1`, `STRATA_MTP_PRIORITY=1`, `STRATA_MTP_FUSE_HEAD_GR=1`
  - `STRATA_MTP_PENALTY=1` (opt-in) — penalty-aware greedy drafts
  - Optional `HFMA2` / Q4 head paths for DFlash2
- **CPU (AVX2) extras**
  - Opt-in Q6 / Q8 multi-token paths
  - `STRATA_NVFP4_AVX2_PACKED=1` for NVFP4 CPU experts
- **Optional extras from `P100-Strata-Special-Kernels`**
  - **NVFP4 (`type 40`) `sm_60` kernels** via `STRATA_NVFP4_SM60=1` (targets `flash_next` geometry; does not affect Qwen4 `IQ3_XXS`)
  - **Standalone NemoChonk 95B target (`strata-nemochonk-p100`)**, ON by default for native CUDA builds with `STRATA_EXPERIMENTAL_SM60=ON` and OFF otherwise (`-DSTRATA_BUILD_NEMOCHONK_P100=ON/OFF` overrides); has its own binary/server via `--port`, not wired into the Strata launcher; `--dflash2 DIR` is compiled in from Special-Kernels 511a175 (MITNC-1.0; untested on GPU in this fork).
