# Tesla P100 PCIe 16 GB (`sm_60`) — Optmus v0.2.41 & 128K Long-Context Benchmarks

Validated on physical **Tesla P100 PCIe 16 GB** hardware (210 W power cap, 80 °C SoftCeiling, 16 GB host RAM, CUDA 12.8, `q4_lite` build, **zero manual Special Kernels env vars** on `0.2.41`).

![Tesla P100 Benchmarks](media/p100-optmus-0241-benchmarks.png)

Raw measurements: [`docs/data/p100-optmus-0241-benchmarks.csv`](data/p100-optmus-0241-benchmarks.csv).

---

## 1. Short & Medium Context (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `--kv int8 --spec 4 --greedy`)

| Prompt / Build | Prefill (tok/s) | Decode (tok/s) | ms/round (MTP) | Ring Wait | Resident Experts | Peak Temp / Power / SM Clk | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2K — Fork `0.2.38` (before)** | 601.16 | 65.52 | 31.5 (3.63) | 23.024 ms | 10,223 / 10,240 | 72 °C / 205.2 W / 1328 MHz | 15,630 MiB |
| **2K — Fork `0.2.41` (defaults)** | **650.85** (+8.3%) | **81.03** (+23.7%) | **24.7** (2.50) | **0.000 ms** | **10,240 / 10,240** | **64 °C / 171.5 W / 1328 MHz** | **15,068 MiB** |
| **16K — Fork `0.2.38` (before)** | 506.61 | 59.50 | 52.5 (6.99) | 39.199 ms | 10,223 / 10,240 | 74 °C / 220.9 W / 797..1328 MHz | 15,602 MiB |
| **16K — Pure Strata v12 + 41 envs** | 776.35 (+53.2%) | 88.88 (+49.4%) | 32.0 (2.99) | 0.000 ms | 10,240 / 10,240 | 72 °C / 207.5 W / 974..1328 MHz | 15,046 MiB |
| **16K — Fork `0.2.41` (defaults)** | **932.85** (+84.1%) | **110.83** (+86.3%) | **28.2** (3.11) | **0.000 ms** | **10,240 / 10,240** | **72 °C / 209.0 W / 1328 MHz** | **15,070 MiB** |

- **Exact greedy parity:** `128 / 128` tokens identical between `0.2.41` (defaults) and `0.2.38` at 16K (`41` rounds, `3.15 tok/round`), `0` NVIDIA Xids.

---

## 2. 128K Long-Context Benchmarks (`--max-context 131072 --kv q4_0 --kv-resident 32768 --spec 4`)

### 2.1 Single-Shot Full-Book Stress Tests (0% KV Cache Reuse)

Workload for *Frankenstein*: full Project Gutenberg text (`frankenstein.txt`, 7,652 lines, 441,034 bytes, ~105.7K Qwen4 tokens) passed in a single prompt with 5 multi-hop factual & verbatim recall questions spanning the header/letters (start), Ingolstadt/De Lacey cottage (middle), Orkneys/Ireland (late third), and the exact final sentence (end).

| Build / Quant | Prompt Tokens | Cold Prefill (tok/s) | TTFT (s) | Decode (tok/s) | MTP Accept | Resident Experts | Peak VRAM | Peak Temp / Avg Power | Quality / Xids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Fork `0.2.38` · `IQ3_XXS`** (Dec 27 baseline) | 105,861 | 334.0 | ~317 s | 22.4 | — | 10,107 / 10,240 | 15.4 GiB | 78 °C / 108 W | Coherent · 0 Xids |
| **Fork `0.2.41` · `IQ3_XXS`** (85% 128K) | 111,411 | **465.0** (+39.2%) | 239.6 s | **36.23** (+61.7%) | — | **10,240 / 10,240** | 15,600 MiB (15.2 GiB) | **76 °C / 93.1 W** (185.4 W pk) | Coherent · 0 Xids |
| **Fork `0.2.41` · `IQ2_S` + CPU Vision** (*Frankenstein* 1-shot) | **106,002** | **467.6** (+40.0%) | **226.9 s** | **46.7** (**+108.5% / 2.08×**) | **556 / 961 (57.9%)** | **10,240 / 10,240** | **13,524 MiB (13.2 GiB, 2.8 GiB free)** | **76 °C / 91.1 W** (129.2 W pk) | **5/5 exact verbatim** · 0 Xids |

**Verified 5/5 verbatim recall on `IQ2_S` at 106,002 tokens (`temperature=0`, single prompt):**
1. **Start (lines 24, 51, 169):** Correctly quoted all 4 Project Gutenberg producers (*Judith Boss, Christy Phillips, Lynn Hanninen, David Meltzer*), HTML credits (*Al Haines*), Letter 1 (*St. Petersburgh, Dec. 11th, 17--*), Letter 2 (*Archangel, 28th March, 17--*), sender (*Robert Walton*), and recipient (*Mrs. Saville / Margaret Saville*, sister).
2. **Early plot (line 1465):** Correctly recalled *November* (*"a dreary night of November"*) and Ingolstadt professors *M. Krempe* (natural philosophy) and *M. Waldman* (chemistry).
3. **Middle (lines 3920–3926):** Correctly recalled *"leathern portmanteau"*, all 3 books (*Paradise Lost*, *Plutarch's Lives*, *the Sorrows of Werter*), and the cottage youth (*Felix*, *Agatha*, *Safie*).
4. **Late third (lines 5175, 5541):** Correctly recalled the *Orkneys*, *Henry Clerval*, and magistrate *Mr. Kirwin*.
5. **Final lines (lines 7270–7278):** Correctly described the creature's funeral-pile vow and quoted the exact final sentence verbatim: `"He was soon borne away by the waves and lost in darkness and distance."`

### 2.2 Real Agentic Multi-Turn Scaling (OpenCode + *Frankenstein*, `IQ2_S` `0.2.41`)

An OpenCode agent read the entire novel sequentially across 9 shell chunks (lines 1–7292) inside a live 128K session, exercising KV prefix reuse, KV streaming (`--kv-resident 32768`), and MTP `--spec 4` up to **90.7% context fill (`118,884 / 131,072` tokens)**:

| Turn | Total Context | KV Reused | New Prefill | Prefill (tok/s) | Generated | Decode (tok/s) | MTP Accepted | KV VRAM Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27,693 | 0 | 27,693 | **834.8** | 838 | **71.1** | 449 / 734 (61.2%) | 99.25% |
| 2 | 39,033 | 28,530 | 10,503 | 641.4 | 85 | **102.0** | 65 / 71 (91.5%) | 99.11% |
| 3 | 50,528 | 39,117 | 11,411 | 674.9 | 74 | **98.0** | 59 / 73 (80.8%) | 98.97% |
| 4 | 61,687 | 50,601 | 11,086 | 658.8 | 75 | **87.8** | 58 / 76 (76.3%) | 98.83% |
| 5 | 73,500 | 61,761 | 11,739 | 589.7 | 74 | 55.3 | 57 / 74 (77.0%) | 98.73% |
| 6 | 84,529 | 73,573 | 10,956 | 396.0 | 74 | 50.9 | 57 / 82 (69.5%) | 98.62% |
| 7 | 95,559 | 84,602 | 10,957 | 395.0 | 74 | 64.5 | 59 / 77 (76.6%) | 98.47% |
| 8 | 106,876 | 95,632 | 11,244 | 442.4 | 75 | **66.8** | 61 / 76 (80.3%) | 98.34% |
| **9 (90.7% ctx)** | **118,884** | **106,950** | **11,934** | **398.0** | **2,545** | **52.5** | **1,611 / 2,355 (68.4%)** | **97.54%** |

- At Turn 9 (`118,884` prompt tokens + `2,545` generated summary tokens = `121,429` total tokens in-flight), OpenCode automatically triggered context compaction (since `118,884 + 8,192 max_output` crossed its context limit), then read the final chunk cleanly and answered all 5 questions accurately (with one minor entity slip introduced by OpenCode's compaction summary; the uncompacted 106,002-token single-shot test above scored 5/5 with zero slips).
- Note on `IQ2_S` VRAM headroom: even with `10,240/10,240` experts resident, MTP active, and CPU vision loaded, `IQ2_S` left **~2.6–2.8 GiB VRAM free** while the entire 131,072-token `q4_0` KV cache requires only `0.70 GiB` — meaning `--kv-resident 131072` (100% HBM2-resident KV cache, zero PCIe KV streaming) fits comfortably on `IQ2_S` as a further optimization.
