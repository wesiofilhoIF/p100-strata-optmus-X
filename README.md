# p100-strata-optmus-X

[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](README.pt-BR.md)

A **Tesla P100 (`sm_60`)** fork of [Strata](https://github.com/Niko1221/Strata) (rebased onto `v0.2.41` / engine `0.1.93`), bringing together community Pascal optimizations with out-of-the-box GP100 defaults and full switch-gated fallback.

> **Status: validated on real Tesla P100 PCIe 16 GB hardware (2026-12-29).**
> Built with CUDA 12.8 (`sm_60`, `q4_lite`) on a physical **Tesla P100 PCIe 16 GB**, `Intel Xeon E5-1650 v3`, `X99-XD4` motherboard, and `16 GB` host RAM. The results in the bullets below were measured on the experimental out-of-tree Rust NVDriver kernel module (`nvidia_rs`, reporting `580.178.04`; local build `e04548fff` with not-yet-published GP100 SoftCeiling patches) with NVIDIA `580.196.11` userspace, at a `210 W` power cap and an `80 °C` SoftCeiling. A later set, measured on 2026-12-31 on the stock NVIDIA kernel module `580.196.11` at `250.00 W`, is published separately: **16K `946.65` / `114.83`, 40K `932.87` / `115.94`, 223K `890.39` / `114.34`, 256K tokens `879.42` / `118.85` tok/s prefill / decode**. There is no explanation for the difference versus the earlier figures. Details: [docs/P100_STOCK_DRIVER_2026-12-31.md](docs/P100_STOCK_DRIVER_2026-12-31.md). Zero manual kernel switches were set on `0.2.41`. All numbers are single runs except 16K `IQ2_S`, which is the median of 3 alternating unthrottled runs; all `%` gains compare strictly same-quant, apples-to-apples configs:
> - **16K (`15,999` tok, `IQ3_XXS`, `--kv int8 --spec 4`):** **932.85 tok/s prefill (+40.2%) / 110.83 tok/s decode (+36.9%)** vs unthrottled upstream `0.2.38` (`10,240/10,240` experts resident; 128/128 greedy parity vs fork `0.2.38`; 53/128 common prefix vs upstream `0.2.38`, where 47 → 41 MTP rounds contribute to the +36.9% decode gain, ~+19% per round).
> - **16K (`15,999` tok, `IQ2_S`, `--kv int8 --spec 4`, 3× alternating unthrottled median):** **942.62 tok/s prefill (+43.1%) / 119.01 tok/s decode (+34.2%)** (`-694 MiB` VRAM, `-4 °C` peak, `-26.9 W` avg / `-42.2 W` peak power vs unthrottled `0.2.38 IQ2_S`, `10,240/10,240` experts resident; one `0.2.38` run dipped to `1303 MHz` — `13 MHz` below the script's `1316 MHz` cutoff — and is included; excluding it gives `+42.8% / +34.9%`).
> - **128K & 256K long context (`IQ2_S` + CPU vision, `--spec 4`):** **467.6 tok/s prefill (+31.5%) / 46.7 tok/s decode (+30.8%)** on **106,002 tokens** (*Frankenstein* 1-shot, `--kv q4_0`, `-820 MiB` VRAM vs `0.2.38 IQ2_S`; 5/5 recall on both versions — 4 factual answers + exact verbatim final sentence; single runs, not temperature-matched: `0.2.38` started at `55 °C`, `0.2.41` at `69 °C`), **52.5 tok/s** at **118,884 tokens** in multi-turn OpenCode, and **512.9 tok/s prefill / 61.9 tok/s decode** on **211,848 tokens (81% of 256K, `--kv int8 --kv-resident 65536`; prompt repeats *Frankenstein* twice + 3 planted needle blocks)** with **9/9 exact recall** (`14,170 MiB` VRAM, `91.1 W` avg, `0` Xids; host cost on 16 GB RAM system: `2.58 GiB` pinned RAM for INT8 KV cache, `12,921 MiB` peak swap with `12,276 MiB` used at start, `18.3 GB` disk read).
> - **1-hour continuous live agentic endurance (`IQ3_XXS`, `3,715 s` @ `1 Hz` telemetry):** **78 live OpenCode turns**, **123,251 tokens generated** at **50.3 tok/s** weighted average (`42.5–90.4 tok/s`), peak **122,763 tokens in-flight (93.7% of 128K)**, `92.4%` KV prefix reuse (`4.99M` tokens), `74.6%` MTP accept, `75 °C` median / `77 °C` max, `86.2 W` avg (`202.8 W` pk), SM clock held at `544 MHz` median by the driver's passive thermal control (starts `~72 °C`, `80 °C` limit; HBM2 remained at `715 MHz`), flat VRAM, and **`0` NVIDIA Xids**.

---

## Strata official vs fork P100

Speed comparison between the **official** Strata `v0.2.41` (tag `v0.2.41`, commit `b931c30`, unmodified) and the **P100 fork** (`bench-0241-404` build, Pascal `sm_60` optimizations), running the same Qwen4 `IQ2_S` model (`--kv int8`, MTP spec 4) on the same Tesla P100 16 GB with the stock NVIDIA driver `580.196.11` at `250 W`. Throughput in tok/s (median of runs, higher is better):

![Prefill: official vs fork](docs/official-vs-fork/prefill_en.svg)

![Decode: official vs fork](docs/official-vs-fork/decode_en.svg)

| Scenario | Prefill official | Prefill fork | Gain | Decode official | Decode fork | Gain |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 662 | 940 | +42% | 88 | 115 | +31% |
| 40K | 657 | 962 | +46% | 94 | 118 | +26% |
| 223K (85%) | 504 | 888 | +76% | 80 | 114 | +43% |
| 256K | 487 | 869 | +78% | 87 | 106 | +22% |

Full comparison, test conditions, output hashes, and caveats: [docs/official-vs-fork/P100_OFFICIAL_VS_FORK.md](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.md) · raw per-run data: [docs/official-vs-fork/results.csv](docs/official-vs-fork/results.csv).

---

## About this project

The main goal is to run **Qwen4 35B A3B GSQ-RCO (`IQ3_XXS` and `IQ2_S`, INT8/Q4_0 KV cache)** at full speed on a **Tesla P100 PCIe 16 GB** paired with a 16 GB RAM host.

Pascal (`sm_60`) lacks Tensor Cores and `dp4a`, so the usual GPU fast paths don't apply — instead, it shines with **FP16 / `HFMA2`** and `XMAD`-based integer math. This fork merges the best publicly available `sm_60` kernels and VRAM-compaction improvements into one codebase, enabled automatically on Pascal GP100 (`sm_60`) cards via `nv_defaults.cpp` while remaining switch-overridable (`STRATA_SM60_PERF=0` disables the main GP100 perf table while keeping the 2 NVFP4 switches; `STRATA_DEFAULTS=026` keeps 7 baseline + 2 NVFP4 switches; any individual switch can be overridden with `=0`).

### Built with AI collaboration

This merge and integration effort was put together using **Claude**, **ChatGPT**, **OpenCode**, and **Antigravity** — porting patches across upstream versions, resolving conflicts, auditing diffs, fixing test/portability issues, and validating benchmarks on physical Tesla P100 hardware.

#### AI models used

No single model did this work. Besides the human maintainer, these models ran tasks on this fork and on the P100 testing around it (implementation, review, debate, benchmarks, documentation):

| Vendor | Models | Main work |
|---|---|---|
| Anthropic | Claude Opus 5.5, Opus 5.6, Sonnet 5.6, Sonnet 5.5, Haiku 5.5 | coordination, code review, benchmarks, charts, docs |
| OpenAI (Codex) | GPT-6.3 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna | independent reviews, kernel/soak evaluation, CUDA debugging, host tooling |
| Google (Antigravity) | Gemini 4 Neon, Gemini 4 Hydrogen, Gemini Helium | implementation, GP100 driver tasks, review, benchmarks, debate |
| xAI | Grok 4.7 | P100/V100 compatibility, driver review, tests |
| Cursor | Composer 2.5 | porting steps, review fixes, debate |
| Tencent | Hy4, Hy4 Flash, Hy4.1 Flash | 0.2.41 port, builds, A/B runs, reports and publishing |
| Alibaba (Qwen) | Qwen4-Max; local Qwen4 35B A3B (also via OpenRouter) | specs, review, debate; agentic tests served by this fork |
| DeepSeek | DeepSeek V4.1 Flash, V4 Pro | notices, docs, audits, ports |
| Xiaomi | MiMo V2.6 Pro | GP100 DP4A / Q8 fix |
| Zhipu | GLM-5.3, GLM-5.4 | test/notice updates, upstream analysis |

Roles are a summary taken from the task history, not a measure of how much each model contributed.

---

## Measured Results (Tesla P100 PCIe 16 GB)

![Tesla P100 Consolidated Benchmark & 1-Hour Endurance Summary](docs/media/p100-optmus-0241-final-summary.png)

![Resumo Consolidado de Benchmarks e Resistência 1h — Tesla P100 (PT-BR)](docs/media/p100-optmus-0241-final-summary-ptbr.png)

<details open>
<summary><strong>Plain-Language Summaries / Resumo para Leigos (PT-BR & EN)</strong></summary>

![Resumo para Leigos — Tesla P100 (PT-BR)](docs/media/p100-optmus-0241-resumo-leigos-ptbr.png)

![Plain-Language Summary — Tesla P100 (EN)](docs/media/p100-optmus-0241-final-summary-simple.png)

</details>

Full breakdown, thermal caveats, detailed 4-panel chart ([docs/media/p100-optmus-0241-benchmarks.png](docs/media/p100-optmus-0241-benchmarks.png)), 5-turn agentic audit SVG ([docs/media/p100-iq3xxs-0241-agentic.svg](docs/media/p100-iq3xxs-0241-agentic.svg)), and raw CSVs: [docs/P100_BENCHMARKS.md](docs/P100_BENCHMARKS.md) · [p100-optmus-0241-benchmarks.csv](docs/data/p100-optmus-0241-benchmarks.csv) · [p100-iq3xxs-0241-1h-agentic-turns.csv](docs/data/p100-iq3xxs-0241-1h-agentic-turns.csv) · [p100-iq3xxs-0241-1h-telemetry-1hz.csv](docs/data/p100-iq3xxs-0241-1h-telemetry-1hz.csv). All percentage deltas compare strictly **same-quant, apples-to-apples configurations**.

### Short & Medium Context (`--kv int8 --spec 4 --greedy --max-new 128`)

| Build / Prompt / Quant | Start → Peak Temp | Prefill (tok/s) | Decode (tok/s) | ms/round (MTP) | Ring Wait | Resident Experts | Power / SM Clk | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K (`1,999` tok) — Upstream `0.2.38` · `IQ3_XXS`** | 42 → 52 °C | 581.11 | 71.47 | 32.0 (3.71) | 23.421 ms | 10,226 / 10,240 | 193.0 W pk / 1328 MHz | 15,630 MiB |
| **2K (`1,999` tok) — Fork `0.2.38` · `IQ3_XXS`** | 64 → 72 °C | 601.16 | 65.52 | 31.5 (3.63) | 23.024 ms | 10,223 / 10,240 | 205.2 W pk / 1328 MHz | 15,630 MiB |
| **2K (`1,999` tok) — Fork `0.2.41` · `IQ3_XXS`** | 57 → 64 °C | **650.85** (+12.0% vs upstr. / +8.3% vs fork) | **81.03** (+13.4% vs upstr. / +23.7% vs fork) | **24.7** (2.50) | **0.000 ms** | **10,240 / 10,240** | **171.5 W pk / 1328 MHz** | **15,068 MiB** |
| **16K (`15,999` tok) — Upstream `0.2.38` · `IQ3_XXS`** | 56 → 71 °C | 665.57 | 80.97 | 33.6 (4.25) | 24.479 ms | 10,226 / 10,240 | 228.4 W pk / 1328 MHz | 15,634 MiB |
| **16K (`15,999` tok) — Fork `0.2.38` · `IQ3_XXS` (throttled)** | 65 → 74 °C | 506.61 | 59.50 | 52.5 (6.99) | 39.199 ms | 10,223 / 10,240 | 220.9 W pk / 797..1328 MHz | 15,602 MiB |
| **16K (`15,999` tok) — Pure Strata v12 + 42 envs · `IQ3_XXS`** | 64 → 72 °C | 776.35 | 88.88 | 32.0 (2.99) | 0.000 ms | 10,240 / 10,240 | 207.5 W pk / 974..1328 MHz | 15,046 MiB |
| **16K (`15,999` tok) — Fork `0.2.41` · `IQ3_XXS`** | 59 → 72 °C | **932.85** (+40.2% vs upstr.) | **110.83** (+36.9% vs upstr.) | **28.2** (3.11) | **0.000 ms** | **10,240 / 10,240** | **209.0 W pk / 1328 MHz** | **15,070 MiB** |
| **16K (`15,999` tok) — Fork `0.2.38` · `IQ2_S` (3× median)** | 50 → 69 °C | 658.94 | 88.65 | 30.3 (3.94) | 0.000 ms | 10,240 / 10,240 | 128.9 W avg (236.2 W pk) / 1303..1328 MHz | 14,926 MiB |
| **16K (`15,999` tok) — Fork `0.2.41` · `IQ2_S` (3× median)** | 52 → 65 °C | **942.62** (+43.1%) | **119.01** (+34.2%) | **25.6** (2.71) | **0.000 ms** | **10,240 / 10,240** | **102.0 W avg (193.9 W pk) / 1316..1328 MHz** | **14,232 MiB** |

### 128K & 256K Long Context (`--spec 4`, `--kv q4_0` / `--kv int8`)

| Build / Workload | Prompt Tokens | Prefill (tok/s) | Decode (tok/s) | Resident Experts | Peak VRAM | Start → Peak Temp / Avg Power (Peak) | Accuracy / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Fork `0.2.41` · `IQ3_XXS`** (85% of 128K 1-shot) | 111,410 | **464.98** (239.6 s pf) | **36.23** | **10,240 / 10,240** | 15,600 MiB (15.2 GiB) | 65 → 76 °C / 93.1 W (185.4 W pk) | MTP 55.1% · coherent · 0 Xids |
| **Fork `0.2.38` · `IQ2_S` + CPU Vision** (*Frankenstein* 1-shot) | **106,002** | 355.7 | 35.7 | 10,240 / 10,240 | 14,344 MiB (14.0 GiB) | 55 → 78 °C / 109.7 W (243.0 W pk) | **5/5 recall (final sentence verbatim)** · MTP 62.5% · 0 Xids |
| **Fork `0.2.41` · `IQ2_S` + CPU Vision** (*Frankenstein* 1-shot) | **106,002** | **467.6** (+31.5%) | **46.7** (+30.8%) | **10,240 / 10,240** | **13,524 MiB (13.2 GiB, -820 MiB)** | 69 → 76 °C / 91.1 W (129.2 W pk) | **5/5 recall (final sentence verbatim)** · MTP 57.9% · 0 Xids |
| **Fork `0.2.41` · `IQ2_S` + CPU Vision** (OpenCode 90.7% ctx) | **118,884** | **398.0** (incr.) | **52.5** | **10,240 / 10,240** | — | — | 97.5% KV VRAM hit · 2,545 tok · 0 Xids |
| **Fork `0.2.41` · `IQ2_S` + CPU Vision** (256K `INT8` 1-shot) | **211,848** (81% 256K) | **512.9** (413.1 s) | **61.9** | **10,240 / 10,240** | **14,170 MiB (13.8 GiB)** | 65 → 76 °C / **91.1 W** (135.1 W pk) | **9/9 exact verbatim** · MTP 70.5% · 95.9% KV hit · 0 Xids |
| **Stock driver `580.196.11`, `250 W`** (16K / 256K, `IQ2_S`, int8) | **15,999** | **946.65** | **114.83** | **10,240 / 10,240** | **15,035 MiB** | 59 → 71 °C / 246.2 W pk | n=1 · no explanation versus earlier rows |
| **Stock driver `580.196.11`, `250 W`** (40K / 256K, `IQ2_S`, int8) | **39,999** | **932.87** | **115.94** | **10,240 / 10,240** | **15,035 MiB** | 57 → 76 °C / 230.7 W pk | n=1 · no explanation versus earlier rows |
| **Stock driver `580.196.11`, `250 W`** (223K / 256K, `IQ2_S`, int8) | **222,821** | **890.39** | **114.34** | **10,240 / 10,240** | **15,047 MiB** | 58 → 80 °C / 236.2 W pk | n=1 · no explanation versus earlier rows |
| **Stock driver `580.196.11`, `250 W`** (256K tokens, `IQ2_S`, int8) | **255,999** | **879.42** | **118.85** | **10,240 / 10,240** | **15,047 MiB** | 59 → 80 °C / 237.1 W pk | n=1 · prompt is the 111K text repeated · no explanation versus earlier rows |
| **Fork `0.2.41` · `IQ3_XXS`** (OpenCode `a3f0c0952` audit) | **27.6K → 52.3K** | **812.6** (T1 cold) | **86.9 → 51.4** | **10,240 / 10,240** | 15,520 MiB card total (556 MiB eng. free) | 71–75 °C | 5 turns · 15,459 tok · MTP 74.5% · 98.3%–99.8% KV hit · [SVG](docs/media/p100-iq3xxs-0241-agentic.svg) |
| **Fork `0.2.41` · `IQ3_XXS`** (1h endurance @ 1 Hz) | **26.8K → 116.5K** (122.8K in-flight) | **404.7** avg (**822.7** T1 cold) | **50.3** avg (42.5–90.4) | **10,240 / 10,240** | 15,596 MiB med (15,854 MiB pk) | 56 → 77 °C (75 °C med) / 86.2 W (202.8 W pk) | 61.9 min · 78 turns · 123,251 tok · MTP 74.6% · 97.7%–99.7% KV hit · 0 Xids |

- **Greedy parity (`0.2.41` defaults vs `0.2.38`):** 128/128 greedy parity vs fork 0.2.38 (`41` rounds, `3.15 tok/round`); 53/128 common prefix vs upstream 0.2.38 (47 → 41 MTP rounds contribute to the +36.9% decode gain, ~+19% per round) at 16K `IQ3_XXS`, and `74/128` common prefix at 2K `IQ3_XXS` and 16K `IQ2_S` vs fork `0.2.38`, with `0` NVIDIA Xids.
- **16K `IQ2_S` 3× median note:** one `0.2.38` run dipped to `1303 MHz` (`13 MHz` below the script's `1316 MHz` cutoff) and is included; excluding it gives `+42.8% / +34.9%`.
- **106K *Frankenstein* caveat:** single runs, not temperature-matched: `0.2.38` started at `55 °C`, `0.2.41` at `69 °C`; `-820 MiB` VRAM vs `0.2.38 IQ2_S`; `5/5` recall on both versions (4 factual answers + exact verbatim final sentence).
- **256K `INT8` prompt & host cost (`16 GB` RAM system):** prompt repeats *Frankenstein* twice + 3 planted needle blocks (`211,848` tokens, `81%` of 256K); `2.58 GiB` pinned RAM for the INT8 KV cache, `12,921 MiB` peak swap (`12,276 MiB` already used at start), and `18.3 GB` disk read during the request.
- **1-hour endurance thermal control:** SM clock held at `544 MHz` median by the driver's passive thermal control (starts `~72 °C`, `80 °C` limit; HBM2 remained at `715 MHz`).
- **128K serving validation (`--max-context 131072 --kv q4_0 --kv-resident 32768 --mtp ... --spec 4`):** `10,240 / 10,240` experts resident (`15,392 MiB` idle / `15,600 MiB` peak on `IQ3_XXS`; `13,524 MiB` peak on `IQ2_S` + CPU vision), zero-doorbell device hit path active, verify CUDA graphs captured cleanly for `T=1..6, 12`, `0` NVIDIA Xids.
- **Key fixes unlocking these numbers out of the box:**
  1. `STRATA_NATIVE_DENSE_ARENA=1` + `STRATA_ROPE_TABLE_SKIP=1` (-5 to -32 MiB) cut ~532–562 MiB of VRAM overhead on `IQ3_XXS` (2K–16K) and ~694–820 MiB on `IQ2_S` (16K–106K), largely by eliminating per-matrix CUDA slab fragmentation, fitting all `10,240 / 10,240` routed experts into VRAM and removing `39.2 ms/round` ring waits (`g_hc_scratch` keeps separate per-class pairs — 8 MiB on `q4_lite` — for concurrent batch-serving and CUDA graph-capture safety).
  2. Added `kq_dense_sm60.cuh` (`STRATA_KQ_DENSE_SM60=1`, MITNC-1.0) hooked into `native_mmvq.cu` (composing cleanly after `q8_packed_mmvq` and bypassing `native_mmvq_il_supported` for covered types).
  3. Fixed `Gemm::bf16()` (`pascal_hgemm` FP16 path with `mult=1` scratch), `Gemm::f16_impl()` (`!took_moe`), and `q4_lite` `2048x512`/`512x2048` shapes in `engine/src/prefill/gemm.cu`.
  4. Enabled the verified GP100 stack by default in `nv_defaults.cpp` (`STRATA_IQ_SM60_IMPL=xmad`, `STRATA_KQ_EXPERT_SM60=1`, `STRATA_KQ_DENSE_SM60=1`, `STRATA_HGEMM_SM60=3`, `STRATA_PATTN_SM60=1`, `STRATA_SELECT_SIMT=3`, `STRATA_ATTN_SM60_HFMA2=1`, `STRATA_Q8_INPLACE_MIN_OUT=128`, `STRATA_GR_Q8_SM60=12`, `STRATA_MTP_HC_Q8=1`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_NATIVE_DENSE_ARENA=1`, `STRATA_ROPE_TABLE_SKIP=1`, and prefill fast switches).

---

## What's inside (vs. upstream Strata v0.2.41)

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

---

## Building for `sm_60`

Requires **CUDA 12.8** (CUDA 13+ dropped `sm_60` support) and a compatible host compiler (e.g. `g++-14`).

Using the included CMake presets (`engine/CMakePresets.json`):

```bash
export PATH=/opt/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/opt/cuda-12.8/lib64

cd engine
cmake --preset p100-sm60
cmake --build --preset p100-sm60
ctest --preset p100-sm60
```

For a CPU-only CLI build (no CUDA required):

```bash
cd engine
cmake --preset p100-optmus-cpu
cmake --build --preset p100-optmus-cpu
ctest --preset p100-optmus-cpu
```

Equivalent explicit flags (if you want to customize paths or disable NemoChonk):

```bash
cmake -S engine -B build/sm60 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/opt/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCUDAToolkit_ROOT=/opt/cuda-12.8 \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_TESTS=ON

ninja -C build/sm60
```

Pass `-DSTRATA_BUILD_NEMOCHONK_P100=OFF` if you want to skip the standalone `strata-nemochonk-p100` target (enabled by default for native CUDA builds with `STRATA_EXPERIMENTAL_SM60=ON`).

### Day-1 P100 Parity Matrix & CI

- **`tools/p100_parity_matrix.py`**: runs the baseline (all experimental switches stripped) vs. each opt-in `sm_60` switch individually, checking greedy output drift, NaN/Inf, and optional `--dump-logits` max absolute diff (outputs JSON and Markdown reports).
- **`.github/workflows/optmus-ci.yml`**: replaces the inherited upstream workflows (which targeted upstream runners/`sm_120`) with a lean CPU CLI/test/syntax workflow plus a manual CUDA 12.8 `sm_60` compile job.

---

## Native CLI (`strata-optmus`) & Arch Linux Package

This fork includes a native C++17 CLI (`strata-optmus`) and engine wrapper (`strata-optmus-engine`) that do not overwrite upstream `/usr/bin/strata`, plus Bash/Fish completions, XDG config management, safe PID-verified lifecycle control, and an Arch Linux `PKGBUILD` (`strata-optmus-git`).

```bash
# Arch Linux installation
cd packaging/arch
makepkg -si

# Quick start
strata-optmus doctor --json
strata-optmus setup --write-config
strata-optmus launch --kernel xmad --model /path/to/model.gguf --dry-run
strata-optmus launch --kernel hfma2 --model /path/to/model.gguf --context 16384 --kv int8
strata-optmus status --json
strata-optmus stop
```

Full documentation: [`docs/CLI-OPTMUS.md`](docs/CLI-OPTMUS.md) and [`packaging/arch/README.md`](packaging/arch/README.md).

---

## Roadmap

- [x] Port and rebase community `sm_60` kernels onto Strata `v0.2.41`
- [x] Compile `q4_lite` / `sm_60` with CUDA 12.8 and run CPU tests (`nv_defaults_test`, `strata_optmus_cli_test` 202/202)
- [x] Integrate optional NemoChonk P100 target and NVFP4 kernels
- [x] Test/UBSan cleanup of the CPU components: `ctest --preset p100-optmus-cpu-san` (ASan + UBSan, UBSan non-recoverable; CPU paths only, GPU paths not covered) passes 262/262 (252 run, 10 skipped for missing hardware such as AVX-512)
- [x] Snapshot sanitization scan of the tracked files at `HEAD` (token-shaped strings, private keys, personal paths; full git history not scanned): clean
- [x] Hardware arrival (Tesla P100 PCIe 16 GB)
- [x] Live GPU validation & 16K `IQ3_XXS` greedy parity (`128/128` exact match vs fork `0.2.38`, `0` NVIDIA Xids)
- [x] Real benchmarks (`IQ3_XXS` 16K: `932.85 / 110.83 tok/s`; `IQ2_S` 16K 3× median: `942.62 / 119.01 tok/s`; `IQ2_S` 106K *Frankenstein*: `467.6 / 46.7 tok/s`, `5/5` recall (final sentence verbatim); `IQ2_S` 256K `INT8` (`211.8K` tok): `512.9 / 61.9 tok/s`, `9/9` exact; `IQ3_XXS` 61.9-min 1 Hz agentic endurance: `78` turns, `123,251` tok @ `50.3 tok/s` avg, `0` Xids)
- [x] Stock-driver matrix, 2026-12-31 (`580.196.11`, `250 W`, `IQ2_S` int8, n=1): 16K `946.65 / 114.83`, 40K `932.87 / 115.94`, 223K `890.39 / 114.34`, 256K tokens `879.42 / 118.85`. There is no explanation for the difference versus the earlier figures. [docs/P100_STOCK_DRIVER_2026-12-31.md](docs/P100_STOCK_DRIVER_2026-12-31.md)
- [x] MITNC-1.0 license notice (`notices/P100-STRATA-SPECIAL-KERNELS.txt`) confirmed by owner for default-enabled ported kernels (`kq_dense_sm60.cuh`), and `g_hc_scratch` restored to separate per-class pairs in `engine/src/core/native_dense.cpp` for concurrent batch-serving & graph-capture safety

---

## Credits & Licenses

Upstream [Strata](https://github.com/Niko1221/Strata) and [qr0n/p100-strata](https://github.com/qr0n/p100-strata) are open-source software under the MIT License. Material ported from [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels) is not uniformly under one license: portions taken through upstream commit `eb3d2e474` (before `86d5528`) remain under the MIT License, while portions taken from commit `511a175` onward (after the upstream license change at `86d5528`) follow the MIT + NO CLAUDE License (MITNC-1.0). MITNC-1.0 is not classified as open-source under the Open Source Initiative definition. Both license texts are preserved in `notices/P100-STRATA-SPECIAL-KERNELS.txt`.

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — upstream inference engine (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — Pascal `sm_60` kernels, NVFP4, and NemoChonk P100 code (MIT for `eb3d2e474` ports; MITNC-1.0 for ports from `511a175` / `86d5528` onward — see `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — `HFMA2` gate/up backend for P100 (MIT — see `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — additional `sm_60` prefill, Q8, HC, and MTP optimizations

All original copyright and license notices are preserved.

> Note: This is an independent fork and is not affiliated with or endorsed by upstream Strata.
