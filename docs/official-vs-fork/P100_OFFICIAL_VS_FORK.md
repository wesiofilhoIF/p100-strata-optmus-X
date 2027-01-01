# Strata 0.2.41 on a Tesla P100: official vs fork

[![Leia em Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](P100_OFFICIAL_VS_FORK.pt-BR.md)

A speed comparison between the **official** Strata release (tag v0.2.41) and a **fork** tuned for the P100 (a 16 GB Pascal GPU), running the same model on the same machine under the same conditions.

> **Note:** this comparison generated **128 tokens** per run and ran with **experts via mmap**. For the 2027-01-01 speed benchmark (1,024 tokens per run, speed only), see [the 2027-01-01 report](../official-vs-fork-2027-01-01/REPORT.md).

## What was compared

- **Strata official**: tag v0.2.41, commit `b931c30`, no changes.
- **Fork P100**: the `bench-0241-404` build, with optimizations specific to Pascal (sm_60).
- **Model**: Qwen4, IQ2_S quantization, with speculative decoding (MTP, spec 4) and int8 KV cache.
- **Metrics**: throughput in tokens per second (tok/s) for two phases:
  - **Prefill** (reading the input): how fast the prompt context is processed.
  - **Decode** (writing the answer): how fast the response tokens are generated.

## Charts

**Prompt reading (prefill)**, tok/s, higher is better:

![Prefill: official vs fork](prefill_en.svg)

**Answer writing (decode)**, tok/s, higher is better:

![Decode: official vs fork](decode_en.svg)

## Results table

Values are the **median** of the runs, rounded to whole numbers, with gains. Per-run raw values are in `results.csv`.

| Scenario | Runs | Prefill official | Prefill fork | Gain | Decode official | Decode fork | Gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16K | 3 | 662 | 940 | +42% | 88 | 115 | +31% |
| 40K | 3 | 657 | 962 | +46% | 94 | 118 | +26% |
| 223K (85%) | 1 | 504 | 888 | +76% | 80 | 114 | +43% |
| 256K | 1 | 487 | 869 | +78% | 87 | 106 | +22% |

## Test conditions

- GPU: Tesla P100 16 GB, NVIDIA driver 580.196.11 (stock, no tuning).
- Power limit: 250 W. Normal fan curve.
- Model pack: Qwen4 IQ2_S, the same for both binaries.
- Context: 256K, int8 KV cache, MTP spec 4, 128 generated tokens per run.
- No `STRATA_*` environment variables set.
- The two binaries were alternated in the same script, with a cooldown between runs (GPU at 63 °C before each start).
- Peak GPU temperature on the long cases: 80 °C for both.
- Median clock under load on the long cases: official 1189 MHz, fork 1303 MHz.
- Peak instantaneous power: official 260 W, fork 250 W.
- Official build: gcc 14, CUDA 12.8.61, `STRATA_EXPERIMENTAL_SM60=ON`, `STRATA_GEOMETRY=q4_lite`.

## Outputs (is the generated text the same?)

The SHA-256 of the generated text was compared for each run (first 16 hex characters):

| Scenario | Official | Fork |
|---|---|---|
| 16K | run 1: `b41ce596e6f757a0`; runs 2 and 3: `a8b1a2d18c7def9f` | `3e53d657faad1acb` in all 3 runs |
| 40K | `62234667a4deddaf` in all 3 runs | runs 1 and 2: `f4f0f3e61eef7db8`; run 3: `d8a61c5001cbb641` |
| 223K (85%) | `e7611b15d211c358` | `e7611b15d211c358` (**identical**) |
| 256K | `92a2d7172be364f5` | `92a2d7172be364f5` (**identical**) |

- At **223K and 256K** the outputs are identical between official and fork.
- At **16K and 40K** the outputs differ between the two binaries, and they also **vary between repeated runs** of the same binary (official at 16K, fork at 40K). The divergence starts at token 74 for 16K and token 41 for 40K.

## Why the fork is faster (as the logs show)

This is the **probable cause**, not an isolated measurement. The logs of each run show:

1. **More Pascal optimizations enabled by default.** The fork's startup log reports `PASCAL_GP100: 52 exact speed switches on by default`; the official build reports `9`. These are P100-specific speed switches that ship enabled.

2. **FP16 (HFMA2) matrix multiplication in prefill.** The fork logs `Tesla P100 native HFMA2 dense cublasHgemm + in-place widen active` and `DMA-free Split-K HFMA2 MoE active`. Neither line appears in the official log.

3. **No expert transfers to the GPU during prefill.** Experts are the weight blocks of the MoE model. When they are not resident in VRAM, they are sent from system memory to the GPU by DMA during execution. The logs count these copies:

   | Scenario | Official: experts copied by DMA during prefill | Fork |
   |---|---:|---:|
   | 16K (run 1) | 6,664 | 0 |
   | 223K (85%) | **92,510** | 0 |
   | 256K | 106,155 | 0 |

   The fork keeps more experts resident in VRAM (520,570 vs 434,224 in the 223K case), so the copies disappear.

**Precision caveat.** The fork's log also says that one path (`STRATA_GR_Q8_SM60=12`, repacked Q8_0 weights) uses FP16 dot products and is *not bit-for-bit identical* to the exact kernels. This could explain the output divergence at 16K and 40K, but **this was not verified**.

## What was not done or measured

- **The effect of each optimization was not measured separately.** We do not know how much comes from each of the 52 switches, from HFMA2, or from the avoided expert copies.
- **The long cases (223K and 256K) have 1 run each.** 16K and 40K have 3 runs each, with small run-to-run variation.
- **No kernel-by-kernel comparison of the two binaries was made.** Only an inventory of the official binary was done.
- No data for other models or other GPUs.

## Binaries

| Binary | SHA-256 (abbreviated) | Origin |
|---|---|---|
| Official | `510460a9cdb882c8…` | Strata tag v0.2.41, commit `b931c30` |
| Fork P100 | `51d425b5592a524a…` | fork build dated 2026-12-30 (fork commit not recorded) |

## Files in this folder

- `prefill_en.svg`, `decode_en.svg`: charts (English). `prefill_pt.svg`, `decode_pt.svg`: charts (Portuguese).
- `P100_OFFICIAL_VS_FORK.pt-BR.md`: full Portuguese version of this document.
