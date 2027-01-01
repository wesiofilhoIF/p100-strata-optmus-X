# Tesla P100 PCIe 16 GB (`sm_60`) — Optmus v0.2.41 vs v0.2.38 Benchmarks

> **Measured on:** **Tesla P100 PCIe 16 GB**, `16 GB` host RAM, CUDA 12.8, `q4_lite` build, **zero manual kernel switches** on `0.2.41`. Sections 1 and 2 used a `210 W` power cap and an `80 °C` SoftCeiling. Section 3 used the stock driver at `250.00 W`. Single runs except 16K `IQ2_S` (median of 3 alternating unthrottled runs). All percentage deltas compare strictly **same-quant, apples-to-apples configurations** (`IQ3_XXS` vs unthrottled `IQ3_XXS`, and `IQ2_S` vs unthrottled `IQ2_S`).
>
> The tables in sections 1 and 2 were measured on the experimental out-of-tree Rust NVDriver kernel module (`nvidia_rs`, reporting `580.178.04`; local build `e04548fff` with not-yet-published GP100 SoftCeiling patches) with NVIDIA `580.196.11` userspace, at a `210 W` power cap and an `80 °C` SoftCeiling. A later stock-driver set, measured on 2026-12-31, is in [section 3](#3-stock-nvidia-driver-250-w-2026-12-31). There is no explanation on this page for the difference between those two sets.

![Tesla P100 Consolidated Benchmark & 1-Hour Endurance Summary](media/p100-optmus-0241-final-summary.png)

Technical summary in PT-BR: [media/p100-optmus-0241-final-summary-ptbr.png](media/p100-optmus-0241-final-summary-ptbr.png) · Plain-language summary charts: [English](media/p100-optmus-0241-final-summary-simple.png) · [PT-BR](media/p100-optmus-0241-resumo-leigos-ptbr.png) · Detailed 4-panel breakdown chart: [media/p100-optmus-0241-benchmarks.png](media/p100-optmus-0241-benchmarks.png).

Raw measurements: [`docs/data/p100-optmus-0241-benchmarks.csv`](data/p100-optmus-0241-benchmarks.csv) · [`docs/data/p100-iq3xxs-0241-1h-agentic-turns.csv`](data/p100-iq3xxs-0241-1h-agentic-turns.csv) · [`docs/data/p100-iq3xxs-0241-1h-telemetry-1hz.csv`](data/p100-iq3xxs-0241-1h-telemetry-1hz.csv).

---

## 1. Short & Medium Context (`--kv int8 --max-context 20480 --spec 4 --spec-min-p 0.5 --greedy --max-new 128`)

### 1.1 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`1,999` and `15,999` prompt tokens)

| Prompt / Build | Start → Peak Temp | Prefill (tok/s) | Decode (tok/s) | ms/round (MTP) | Ring Wait | Resident Experts | Peak Power / SM Clk | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K (`1,999` tok) — Upstream `0.2.38` (unthrottled)** | 42 → 52 °C | 581.11 | 71.47 | 32.0 (3.71) | 23.421 ms | 10,226 / 10,240 | 193.0 W / 1328 MHz | 15,630 MiB |
| **2K (`1,999` tok) — Fork `0.2.38`** | 64 → 72 °C | 601.16 | 65.52 | 31.5 (3.63) | 23.024 ms | 10,223 / 10,240 | 205.2 W / 1328 MHz | 15,630 MiB |
| **2K (`1,999` tok) — Fork `0.2.41` (defaults)** | 57 → 64 °C | **650.85** (+12.0% vs upstr. / +8.3% vs fork) | **81.03** (+13.4% vs upstr. / +23.7% vs fork) | **24.7** (2.50) | **0.000 ms** | **10,240 / 10,240** | **171.5 W / 1328 MHz** | **15,068 MiB** |
| **16K (`15,999` tok) — Upstream `0.2.38` (unthrottled)** | 56 → 71 °C | 665.57 | 80.97 | 33.6 (4.25) | 24.479 ms | 10,226 / 10,240 | 228.4 W / 1328 MHz | 15,634 MiB |
| **16K (`15,999` tok) — Fork `0.2.38` (throttled)** | 65 → 74 °C | 506.61 | 59.50 | 52.5 (6.99) | 39.199 ms | 10,223 / 10,240 | 220.9 W / 797..1328 MHz | 15,602 MiB |
| **16K (`15,999` tok) — Pure Strata v12 + 42 envs** | 64 → 72 °C | 776.35 | 88.88 | 32.0 (2.99) | 0.000 ms | 10,240 / 10,240 | 207.5 W / 974..1328 MHz | 15,046 MiB |
| **16K (`15,999` tok) — Fork `0.2.41` (defaults)** | 59 → 72 °C | **932.85** (+40.2% vs upstr.) | **110.83** (+36.9% vs upstr.) | **28.2** (3.11) | **0.000 ms** | **10,240 / 10,240** | **209.0 W / 1328 MHz** | **15,070 MiB** |

- **2K Upstream `0.2.38` decode details:** `56` total rounds (`55` MTP draft rounds; `1791.0 ms` total decode, `32.0 ms/round`, `3.71 ms` MTP draft, `23.421 ms` ring wait, `10,226 / 10,240` experts resident).
- **Thermal caveat on 16K `IQ3_XXS`:** the earlier fork `0.2.38` run (`506.61 / 59.50 tok/s`) started hotter (`65 °C`) and throttled down to `797 MHz`, and the `Pure Strata v12 + 42 envs` run started at `64 °C` (`974..1328 MHz`). Against the unthrottled `upstream 0.2.38` run (`56 °C` start, `1328 MHz`), `0.2.41` gains **+40.2% prefill / +36.9% decode** and cuts `-564 MiB` VRAM.
- **Greedy parity (`IQ3_XXS`):** 128/128 greedy parity at 16K vs fork 0.2.38 (`41` rounds, `3.15 tok/round`); 53/128 common prefix at 16K vs upstream 0.2.38 (47 → 41 MTP rounds contribute to the +36.9% decode gain, ~+19% per round); and `74 / 128` common prefix at 2K against fork `0.2.38`, with `0` NVIDIA Xids.

### 1.2 `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` (identical `15,999`-token prompt & flags, median of 3 alternating unthrottled runs)

| Prompt / Build | Start → Peak Temp | Prefill (tok/s) | Decode (tok/s) | Rounds / MTP (accept %) | Ring Wait | Resident Experts | Avg & Peak Power / SM Clk | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **16K — Fork `0.2.38`** (median of 3) | 50 → 69 °C | 658.94 (24.28 s) | 88.65 (1.44 s) | 47 rds · 3.94 ms/rd (82.0%) | 0.000 ms | 10,240 / 10,240 | 128.9 W avg (236.2 W pk) / 1303..1328 MHz | 14,926 MiB |
| **16K — Fork `0.2.41` (defaults)** (median of 3) | 52 → 65 °C | **942.62** (**+43.1%**, 16.97 s) | **119.01** (**+34.2%**, 1.08 s) | **42 rds · 2.71 ms/rd** (83.8%) | **0.000 ms** | **10,240 / 10,240** | **102.0 W avg (193.9 W pk) / 1316..1328 MHz** | **14,232 MiB** (-694 MiB) |

**Per-run alternating breakdown (`0.2.38` ↔ `0.2.41`, `nvidia-smi` 0.5 s polling; clean vs throttled runs were separated by active SM clock polling, `>= 1316 MHz` cutoff vs `974 MHz` thermal step-down — `nvidia-smi` reported `clocks_event_reasons.active = 0x0000000000000000`, which does not prove absence of throttling because NVDriver's passive SoftCeiling does not set NVIDIA's SW thermal clock-event bit, so throttled runs also show `0x0`):**

| Run (chronological) | Status | Start → Peak Temp | Active SM Clk | Avg / Peak Power | Peak VRAM | Prefill (tok/s) | Decode (tok/s) | Rounds / MTP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `0.2.38` slot 1 (attempt 1) | `THROTTLED` (repeated) | 55 → 72 °C | 974..1328 MHz | 130.9 / 234.5 W | 14,926 MiB | 639.71 | 71.78 | 47 · 4.97 ms (82.0%) |
| `0.2.38` slot 1 (clean #1) | **CLEAN** | 53 → 71 °C | 1316..1316 MHz | 123.4 / 237.1 W | 14,926 MiB | 658.94 | 88.65 | 48 · 3.88 ms (82.7%) |
| `0.2.41` slot 1 (clean #1) | **CLEAN** | 53 → 67 °C | 1328..1328 MHz | 106.2 / 193.9 W | 14,232 MiB | 943.80 | 119.02 | 42 · 2.71 ms (83.8%) |
| `0.2.38` slot 2 (attempt 1) | `THROTTLED` (repeated) | 53 → 72 °C | 974..1328 MHz | 133.5 / 239.0 W | 14,926 MiB | 658.83 | 71.50 | 47 · 4.97 ms (82.0%) |
| `0.2.38` slot 2 (attempt 2) | `THROTTLED` (repeated) | 54 → 72 °C | 974..1328 MHz | 121.5 / 232.1 W | 14,926 MiB | 648.12 | 70.47 | 47 · 4.93 ms (81.8%) |
| `0.2.38` slot 2 (clean #2) | **CLEAN** | 50 → 69 °C | 1303..1316 MHz | 128.9 / 235.7 W | 14,926 MiB | 652.01 | 89.78 | 47 · 3.95 ms (82.0%) |
| `0.2.41` slot 2 (clean #2) | **CLEAN** | 52 → 65 °C | 1316..1328 MHz | 101.4 / 197.6 W | 14,232 MiB | 939.59 | 114.17 | 42 · 2.71 ms (82.2%) |
| `0.2.38` slot 3 (clean #3) | **CLEAN** | 50 → 68 °C | 1316..1328 MHz | 128.9 / 236.2 W | 14,926 MiB | 661.44 | 87.83 | 47 · 3.94 ms (82.0%) |
| `0.2.41` slot 3 (clean #3) | **CLEAN** | 52 → 65 °C | 1328..1328 MHz | 102.0 / 188.2 W | 14,232 MiB | 942.62 | 119.01 | 42 · 2.70 ms (83.8%) |

- **Why the earlier single run was replaced:** an earlier single-shot run starting at `66 °C` let both builds cross the `72 °C` thermal step-down (`0.2.38` dropped to `759 MHz` → `433.27 / 58.47 tok/s`; `0.2.41` dropped to `974 MHz` → `759.28 / 92.76 tok/s`), inflating the apparent gain to `+75.2% / +58.6%`. Re-testing in 3 alternating pairs from a cool baseline (`50–53 °C`, pair delta `<= 2 °C`, marking and repeating any attempt that stepped down to `974 MHz`) isolates the true unthrottled software gain: **+43.1% prefill / +34.2% decode**, while also running **4 °C cooler** (`65 °C` vs `69 °C` peak), **-26.9 W average / -42.2 W peak power**, and **-694 MiB VRAM** (`0.2.38` tripped the `72 °C` SoftCeiling on 3 attempts from `53–55 °C` due to `232–239 W` bursts; `0.2.41` stayed unthrottled on all 3 attempts). **Cutoff disclosure:** one `0.2.38` run dipped to `1303 MHz` (`13 MHz` below the script's `1316 MHz` cutoff) and is included; excluding it gives `+42.8% / +34.9%`.
- **Greedy parity & Xids (`IQ2_S`):** `128 / 128` exact internal match across all 3 `0.2.38` runs and all 3 `0.2.41` runs; `74 / 128` common prefix between `0.2.41` and `0.2.38` (so speculative round counts differed: `47` vs `42` rounds), all `10,240 / 10,240` experts resident (`0.000 ms` ring wait), and `0` NVIDIA Xids.

---

## 2. 128K Long-Context Benchmarks (`--max-context 131072 --kv q4_0 --kv-resident 32768 --spec 4`)

### 2.1 Single-Shot Full-Book Stress Tests (0% KV Cache Reuse)

Workload for *Frankenstein*: full Project Gutenberg text (`frankenstein.txt`, 7,652 lines, 441,034 bytes, ~105.7K Qwen4 tokens of novel text; `106,002` total prompt tokens including framing and questions) passed in a single prompt (`temperature=0`, `max_tokens=2048`) with 5 multi-hop factual and verbatim recall questions spanning the header/letters (start), Ingolstadt (early plot), De Lacey cottage (middle), Orkneys/Ireland (late third), and the exact final sentence (end).

| Build / Quant | Prompt Tokens | Cold Prefill (tok/s) | TTFT (s) | Decode (tok/s) | MTP Accept | Resident Experts | Peak VRAM | Start → Peak Temp / Avg & Peak Power | Quality / Xids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Fork `0.2.41` · `IQ3_XXS`** (85% of 128K) | 111,410 | **464.98** (239.6 s pf) | 242.2 s | **36.23** | 59 / 107 (55.1%) | **10,240 / 10,240** | 15,600 MiB (15.2 GiB) | 65 → 76 °C / 93.1 W avg (185.4 W pk) | Coherent PT-BR · 0 Xids |
| **Fork `0.2.38` · `IQ2_S` + CPU Vision** (*Frankenstein* 1-shot) | **106,002** | 355.7 | 298.3 s | 35.7 | 561 / 898 (62.5%) | 10,240 / 10,240 | 14,344 MiB (14.0 GiB) | 55 → 78 °C / 109.7 W avg (243.0 W pk) | **5/5 recall (final sentence verbatim)** · 0 Xids |
| **Fork `0.2.41` · `IQ2_S` + CPU Vision** (*Frankenstein* 1-shot) | **106,002** | **467.6** (**+31.5%** vs `0.2.38` IQ2_S) | **226.9 s** (-71.4 s) | **46.7** (**+30.8%** vs `0.2.38` IQ2_S) | 556 / 961 (57.9%) | **10,240 / 10,240** | **13,524 MiB (13.2 GiB, -820 MiB)** | 69 → 76 °C / 91.1 W avg (129.2 W pk) | **5/5 recall (final sentence verbatim)** · 0 Xids |

- **No percentage on 128K `IQ3_XXS`:** the older `0.2.38` `IQ3_XXS` run (`105,861` tokens, `334.4` prefill / `23.1` decode in logs) used `--spec 2`, `145` reused tokens, `10,107` resident experts, and a different prompt (and an earlier `10,240`-expert run hit `33.9 tok/s` decode), so it is not an apples-to-apples baseline for `0.2.41` `--spec 4`.
- **Power caveat on 106K `IQ2_S`:** single runs, not temperature-matched: `0.2.38` started at `55 °C` (clocks up to `1328 MHz`), `0.2.41` at `69 °C` (clocks capped at `<= 974 MHz`), so the lower average power (`91.1 W` vs `109.7 W`) reflects starting temperature/clock state rather than a pure software power reduction — making the `+31.5%` prefill and `+30.8%` decode speedup achieved despite lower clocks all the more notable. Both versions scored `5/5` recall (4 factual answers + exact verbatim final sentence); `-820 MiB` VRAM vs `0.2.38 IQ2_S`.

**Verified 5/5 recall on both `0.2.38` and `0.2.41` `IQ2_S` at 106,002 tokens (`temperature=0`, single prompt; 4 factual answers + exact verbatim final sentence):**
1. **Start (lines 24, 51, 169):** Correctly quoted all 4 Project Gutenberg producers (*Judith Boss, Christy Phillips, Lynn Hanninen, David Meltzer*), HTML credits (*Al Haines*), Letter 1 (*St. Petersburgh, Dec. 11th, 17--*), Letter 2 (*Archangel, 28th March, 17--*), sender (*Robert Walton*), and recipient (*Mrs. Saville / Margaret Saville*, sister).
2. **Early plot (line 1465):** Correctly recalled *November* (*"a dreary night of November"*) and Ingolstadt professors *M. Krempe* (natural philosophy) and *M. Waldman* (chemistry).
3. **Middle (lines 3920–3926):** Correctly recalled *"leathern portmanteau"*, all 3 books (*Paradise Lost*, *Plutarch's Lives*, and the *Sorrows of Werter*), and the cottage residents (*Felix*, *Agatha*, *Safie*).
4. **Late third (lines 5175, 5541):** Correctly recalled the *Orkneys*, *Henry Clerval*, and magistrate *Mr. Kirwin*.
5. **Final lines (lines 7270–7278):** Correctly described the creature's funeral-pile vow and quoted the exact final sentence verbatim: `"He was soon borne away by the waves and lost in darkness and distance."`

### 2.2 Real Agentic Multi-Turn Scaling (OpenCode + *Frankenstein*, `IQ2_S` `0.2.41`)

An OpenCode agent read the entire novel sequentially across 9 shell chunks (lines 1–7,292) inside a live 128K session, exercising KV prefix reuse, KV streaming (`--kv-resident 32768`), and MTP `--spec 4` up to **90.7% context fill (`118,884 / 131,072` tokens)**:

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

- At Turn 9 (`118,884` prompt tokens + `2,545` generated summary tokens = `121,429` total tokens in-flight), OpenCode triggered automatic context compaction (prompt dropped to `28,071` on the next turn), then read the final chunk and produced the final answer. That post-compaction answer contained a minor name error originating from OpenCode's compaction summary (attributing Margaret Saville to Victor instead of Robert Walton), so it is not counted as an error-free verbatim run. By contrast, in the uncompacted 106,002-token single-shot tests above, both `0.2.38` and `0.2.41` `IQ2_S` scored 5/5 recall (4 factual answers + exact verbatim final sentence) with zero errors.
- Note on `IQ2_S` VRAM headroom: even with `10,240 / 10,240` experts resident, MTP active, and CPU vision loaded, `0.2.41` `IQ2_S` left **~2.6–2.8 GiB VRAM free** while the entire 131,072-token `q4_0` KV cache requires `0.70 GiB` — so `--kv-resident 131072` (100% HBM2-resident KV cache, zero PCIe KV streaming) should fit on `IQ2_S` (not yet benchmarked).

### 2.3 Live Multi-Turn Agentic Audit on `IQ3_XXS` `0.2.41` (`a3f0c0952` — separate `g_hc_scratch` verification)

After restoring separate per-class `g_hc_scratch` pairs in `engine/src/core/native_dense.cpp` (`a3f0c0952`, `+8 MiB` VRAM on `q4_lite` for batch-serving and CUDA graph-capture safety), a live 5-turn read-only OpenCode agentic session audited the installed `0.2.41` stack using `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`--max-context 131072 --kv q4_0 --kv-resident 32768 --spec 4 --spec-min-p 0.5 --prefill 4096`):

![Tesla P100 Live OpenCode Agentic Audit on IQ3_XXS 0.2.41](media/p100-iq3xxs-0241-agentic.svg)

| Turn | Total Context | KV Reused | New Prefill | Prefill (tok/s) | Generated | Decode (tok/s) | MTP Accepted | KV VRAM Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27,558 | 0 | 27,558 | **812.6** | 385 | **86.9** | 270 / 347 (77.8%) | 98.33% |
| 2 | 28,913 | 27,942 | 971 | 445.8 | 1,501 | **84.3** | 980 / 1,203 (81.5%) | 99.50% |
| 3 | 38,763 | 30,413 | 8,350 | **575.2** | 5,143 | **70.0** | 3,301 / 4,388 (75.2%) | 99.76% |
| 4 | 45,879 | 43,905 | 1,974 | 309.8 | 4,401 | 47.6 | 2,708 / 3,964 (68.3%) | 99.80% |
| 5 | 52,341 | 50,279 | 2,062 | 307.0 | 4,029 | **51.4** | 2,711 / 3,476 (78.0%) | 99.76% |

- **Post-`a3f0c0952` VRAM & residency confirmation:** all `10,240 / 10,240` experts (`11.28 GiB`) remained resident in VRAM with `52` `sm_60` default switches active and `T=1..6, 12` verify graphs captured (`290 ms` warm-up). Engine-reported free VRAM at load moved from `564 MiB` to **`556 MiB`** (exact `-8 MiB` delta for separate `g_hc_scratch` pairs; `472 MiB` free per the engine at the first request), while live `nvidia-smi` spot checks showed `15,520 / 16,384 MiB` card total (`15,264 MiB` engine + `256 MiB` idle background CUDA context), `71–75 °C`, and `0` NVIDIA Xids.
- **Agentic output quality:** across `15,459` generated tokens (`9,970 / 13,378 = 74.5%` weighted MTP acceptance), the local `IQ3_XXS` agent ran real file/shell checks, verified the binary/config/rollback integrity, independently detected that the checkout `HEAD` was 1 docs commit ahead (`9af96a57e`) of `a3f0c0952`, and confirmed the exact `-8 MiB` VRAM delta from the engine log.

### 2.4 1-Hour Continuous Live Agentic Endurance Test (`3,715 s` @ `1 Hz`, `IQ3_XXS` `0.2.41`)

To validate long-duration thermal, power, memory, and inference stability under sustained real tool-calling load, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`0.2.41` `a3f0c0952`, `--max-context 131072 --kv q4_0 --kv-resident 32768 --spec 4 --spec-min-p 0.5 --prefill 4096`) ran **5 chained read-only OpenCode codebase-audit phases** for **61.9 minutes (`3,715.0 s`)** while logging hardware telemetry every **1.0 s** ([`p100-iq3xxs-0241-1h-telemetry-1hz.csv`](data/p100-iq3xxs-0241-1h-telemetry-1hz.csv)) alongside all **78 completed engine requests** ([`p100-iq3xxs-0241-1h-agentic-turns.csv`](data/p100-iq3xxs-0241-1h-agentic-turns.csv)):

| Endurance Metric (61.9 min · 1 Hz telemetry) | Measured Value | Notes |
|---|---:|---|
| **Duration / Active GPU Duty** | **3,715.0 s (61.9 min)** / **94.3%** | `3,663` loaded 1 Hz samples (`3,455` active compute samples) |
| **Completed Live Agentic Requests** | **78 turns** | 5 chained read-only engineering audit phases + automatic compaction |
| **Total Generated Tokens / Weighted Decode** | **123,251 tok** / **50.27 tok/s** | Range `42.5–90.4 tok/s`, median `52.6 tok/s` (`2,451.8 s` total decode) |
| **New Prefill Tokens / KV Prefix Reuse** | **410,189 tok** (`404.7 tok/s` avg) / **4,990,195 reused (92.4%)** | Chunks `>= 1K` tok: `245.9–822.7 tok/s` (median `363.0 tok/s`) |
| **Peak Context Reached** | **116,532 prompt / 122,763 in-flight (93.7% of 128K)** | Turn 61 (`116.5K` prompt) decoded `5,973 tok` at `51.5 tok/s`, then compacted cleanly |
| **MTP Draft Acceptance (`--spec 4`)** | **79,947 / 107,188 (74.59%)** | Zero-doorbell CUDA verify graphs active (`T=1..6, 12`) |
| **KV Streaming VRAM Hit Rate** | **97.67%–99.65%** (median **98.38%**) | `32,768` resident cells in VRAM + `0.70 GiB` pinned RAM (`10,240/10,240` experts in VRAM) |
| **GPU Temp (1 Hz, loaded)** | **75.0 °C median** (`56–77 °C`, p95 `76 °C`) | Never touched the `80 °C` SoftCeiling limit over 61.9 min |
| **GPU Power (1 Hz, loaded)** | **86.2 W avg** (`88.3 W` active avg, **202.8 W peak**) | Strictly below the `210 W` board power cap across all 3,715 s |
| **Active SM / HBM2 Clocks** | **544–1,328 MHz SM** (`544 MHz` median) / **715 MHz HBM2** | SM clock held at `544 MHz` median by the driver's passive thermal control (starts `~72 °C`, `80 °C` limit; HBM2 remained at `715 MHz`, full `732 GB/s`), sustaining `~50 tok/s` decode at `86 W` |
| **Card VRAM / NVIDIA Xids** | **15,596 MiB median** (`15,854 MiB` peak) / **0 Xids** | Flat VRAM across all 78 turns (zero memory leak); `nvidia-smi` reported `clocks_event_reasons = 0x0` (does not detect NVDriver's passive SoftCeiling throttling) |

- **Compaction note:** Phases 1 and 2 pushed OpenCode's compaction summary past its client-configured `8,192`-token output ceiling (`114.6K` and `113.3K` prompts generating `8,192` tokens at `49.6` and `50.4 tok/s`), while Phases 3, 4 (which compacted cleanly from `116.5K` → `49.0K` and completed at `52.8 tok/s`), and 5 completed end-to-end with verified line-by-line code audits. All 78 engine requests completed cleanly with `0` NVIDIA Xids.

### 2.5 256K Long-Context Validation (`--max-context 262144 --kv int8 --kv-resident 65536 --spec 4`, `IQ2_S` + CPU Vision `0.2.41`)

Using the ~2.6 GiB VRAM headroom left by `0.2.41` `IQ2_S`, we configured a dedicated **256K (`262,144`)** profile with **`--kv int8 --kv-resident 65536`** (keeping the same 25% VRAM-resident ratio as `32,768 / 131,072`, with `2.58 GiB` of pinned host RAM for the full 256K INT8 KV cache) and tested a single-shot **`211,848`-token prompt** (`81%` of 256K, `0%` KV reuse: 2× full *Frankenstein* novel + 3 unique needle blocks planted at token ~100, ~106,000, and ~211,000, `temperature=0`, `max_tokens=1024`):

| Build / Config | Prompt Tokens | Cold Prefill (tok/s) | Decode (tok/s) | MTP Accept | KV VRAM Hit | Resident Experts | Peak VRAM | Temp / Avg & Peak Power | Accuracy / Xids |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Fork `0.2.41` · `IQ2_S` + CPU Vision (`256K INT8`)** | **211,848** (81% of 256K) | **512.9** (413.1 s) | **61.9** (589 tok in 9.51 s) | **375 / 532 (70.5%)** | **95.93%** (630.4 MiB RAM read) | **10,240 / 10,240** | **14,170 MiB** (13.84 GiB; 1,724 MiB eng. free) | 65 → 76 °C / **91.1 W avg** (135.1 W pk) | **9/9 exact verbatim** · **0 Xids** |

- **Prompt composition & host cost (16 GB RAM system):** the prompt repeats *Frankenstein* twice + 3 planted needle blocks (`211,848` tokens, `81%` of 256K). Host memory and I/O cost: `2.58 GiB` pinned RAM for the INT8 KV cache, `12,921 MiB` peak swap (`12,276 MiB` already used at start), and `18.3 GB` disk read during the request.
- **Why 212K `INT8` ran faster than 106K `q4_0`:** switching KV cache from `q4_0` to `int8` activates both Pascal `sm_60` INT8 attention fast paths (`STRATA_PATTN_SM60=1` in prefill and `STRATA_ATTN_SM60_HFMA2=1` FlashDecoding in decode), delivering **`512.9 tok/s` cold prefill** and **`61.9 tok/s` decode** at **211,848 tokens** while keeping **all `10,240 / 10,240` experts resident**, `~1.72 GiB` engine-free VRAM after CUDA verify graph capture (`T=1..6, 12`), `91.1 W` average power, `76 °C` peak temp, and `0` NVIDIA Xids.
- **9/9 exact recall:** retrieved all 3 start needles (codeword, researcher, observatory), all 3 midpoint needles at ~106K tokens (codeword, vessel, cargo), both end needles at ~211K tokens (codeword, checksum), and the exact verbatim final sentence of *Frankenstein*.

---

## 3. Stock NVIDIA driver, 250 W (2026-12-31)

Measured on the stock NVIDIA kernel module `580.196.11`, power limit `250.00 W`, Strata binary sha256 `51d425b5592a524a4c709a6c2bd72e0b139f58a1ee17a0c59852e490b07be5c2`, Qwen4 `IQ2_S`, `--kv int8`, 256K context, greedy, `128` new tokens. One run per scenario.

**There is no explanation for the difference versus the `512.9` tok/s figure in section 2.5.** That earlier run used `211,848` tokens, `nvidia_rs`, `210 W`, and SoftCeiling. The stock-driver runs below used other prompts, `250 W`, and the stock module. The table is a measurement of that configuration.

| Scenario | Prompt tokens | Prefill tok/s | Decode tok/s | Peak °C | Busy clock min/med MHz | Peak W |
|---|---:|---:|---:|---:|---:|---:|
| 16K / 256K | 15999 | 946.65 | 114.83 | 71 | 1189/1328 | 246.2 |
| 40K / 256K | 39999 | 932.87 | 115.94 | 76 | 1303/1328 | 230.7 |
| 223K / 256K | 222821 | 890.39 | 114.34 | 80 | 1101/1316 | 236.2 |
| 256K tokens / 256K ctx | 255999 | 879.42 | 118.85 | 80 | 1126/1303 | 237.1 |

Full note, charts, and raw CSVs: [P100_STOCK_DRIVER_2026-12-31.md](P100_STOCK_DRIVER_2026-12-31.md).
