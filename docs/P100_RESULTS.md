[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](P100_RESULTS.pt-BR.md)

[← Back to the README](../README.md)
# Measured Results (Tesla P100 PCIe 16 GB)

![Tesla P100 Consolidated Benchmark & 1-Hour Endurance Summary](media/p100-optmus-0241-final-summary.png)

![Resumo Consolidado de Benchmarks e Resistência 1h — Tesla P100 (PT-BR)](media/p100-optmus-0241-final-summary-ptbr.png)

<details open>
<summary><strong>Plain-Language Summaries / Resumo para Leigos (PT-BR & EN)</strong></summary>

![Resumo para Leigos — Tesla P100 (PT-BR)](media/p100-optmus-0241-resumo-leigos-ptbr.png)

![Plain-Language Summary — Tesla P100 (EN)](media/p100-optmus-0241-final-summary-simple.png)

</details>

Full breakdown, thermal caveats, detailed 4-panel chart ([docs/media/p100-optmus-0241-benchmarks.png](media/p100-optmus-0241-benchmarks.png)), 5-turn agentic audit SVG ([docs/media/p100-iq3xxs-0241-agentic.svg](media/p100-iq3xxs-0241-agentic.svg)), and raw CSVs: [docs/P100_BENCHMARKS.md](P100_BENCHMARKS.md) · [p100-optmus-0241-benchmarks.csv](data/p100-optmus-0241-benchmarks.csv) · [p100-iq3xxs-0241-1h-agentic-turns.csv](data/p100-iq3xxs-0241-1h-agentic-turns.csv) · [p100-iq3xxs-0241-1h-telemetry-1hz.csv](data/p100-iq3xxs-0241-1h-telemetry-1hz.csv). All percentage deltas compare strictly **same-quant, apples-to-apples configurations**.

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
| **Fork `0.2.41` · `IQ3_XXS`** (OpenCode `a3f0c0952` audit) | **27.6K → 52.3K** | **812.6** (T1 cold) | **86.9 → 51.4** | **10,240 / 10,240** | 15,520 MiB card total (556 MiB eng. free) | 71–75 °C | 5 turns · 15,459 tok · MTP 74.5% · 98.3%–99.8% KV hit · [SVG](media/p100-iq3xxs-0241-agentic.svg) |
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
