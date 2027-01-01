[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](FEATURES.pt-BR.md)

[← Back to the README](../README.md)
# What's inside (vs. upstream Strata v0.2.35)

All features below are **disabled by default**:

- **IQ2 / IQ3 Pascal experts**
  - `STRATA_IQ_SM60_IMPL=xmad` with optional `STRATA_IQ_SM60_SMEM_GRID` and `STRATA_IQ_SM60_SMEM_SIGNS` (codebook and sign lookup tables in shared memory)
  - Alternative `HFMA2` gate/up backend from `qr0n/p100-strata` for A/B testing
- **Prefill optimizations**
  - `STRATA_P100_PREFILL_FAST` profile for `sm_60`
  - `STRATA_PF_H2_SM60=1` to run routed prompt experts as `half2` tiles
  - `HFMA2` HGEMM with split-K
- **Attention & QSA**
  - `HFMA2` decode backend for INT8 KV cache
  - `HFMA2` block scorers for QSA selection (prefill & decode)
- **Q8_0 & Hyper-Connections (HC)**
  - `STRATA_Q8_SM60_HFMA2` — FP16 block dots for Q8_0 GEMV
  - `STRATA_GR_Q8_SM60=12` — packed-plane `HFMA2` HC kernels
- **Speculative decoding (MTP & DFlash2)**
  - `STRATA_MTP_HC_Q8=1` — Q8_0 copies of the draft block's HC projections
  - `STRATA_MTP_PENALTY=1` — penalty-aware greedy drafts
  - Optional `HFMA2` / Q4 head paths for DFlash2
- **CPU (AVX2) extras**
  - Opt-in Q6 / Q8 multi-token paths
  - `STRATA_NVFP4_AVX2_PACKED=1` for NVFP4 CPU experts
- **Optional extras from `P100-Strata-Special-Kernels`**
  - **NVFP4 (`type 40`) `sm_60` kernels** via `STRATA_NVFP4_SM60=1` (targets `flash_next` geometry; does not affect Qwen4 `IQ3_XXS`)
  - **Standalone NemoChonk 95B target (`strata-nemochonk-p100`)**, off by default (`-DSTRATA_BUILD_NEMOCHONK_P100=ON`). CLI only; `--dflash2` is unavailable in this build (upstream source was not published).
