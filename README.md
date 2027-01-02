# p100-strata-optmus-X

[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](README.pt-BR.md)

A **Tesla P100 (`sm_60`)** fork of [Strata](https://github.com/Niko1221/Strata) (rebased onto `v0.2.41` / engine `0.1.93`), bringing together community Pascal optimizations with out-of-the-box GP100 defaults and full switch-gated fallback.

> **Status: validated on real Tesla P100 PCIe 16 GB hardware (2026-12-29).**

In plain terms, this fork adapts the Strata LLM inference engine to get the most out of the **NVIDIA Tesla P100 (`sm_60`, 16 GB HBM2)** — a Pascal GPU without Tensor Cores or `dp4a`, relying instead on **FP16 / `HFMA2`** and `XMAD` integer math. Its main target is **Qwen4-35B-A3B GSQ-RCO (`IQ3_XXS` and `IQ2_S`, INT8/`Q4_0` KV cache)** on a single **Tesla P100 PCIe 16 GB** (`Intel Xeon E5-1650 v3`, `X99-XD4`, `16 GB` host RAM, CUDA 12.8 `q4_lite`). Optimizations turn on automatically on GP100 cards and can be disabled via switches.

- **Current release:** [`v0.2.41-p100-optmus-1`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/releases/tag/v0.2.41-p100-optmus-1) (includes portions under MITNC-1.0 — see [Credits & Licenses](#credits-and-licenses))
- **MIT-only branch:** [`p100-optmus-0235-mit`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0235-mit) (previous `main` state, Strata `v0.2.35`, MIT-licensed code only)

## Quick Navigation

- [Official Strata vs P100 Fork (2027-01-01)](#official-strata-vs-p100-fork-2027-01-01) — Head-to-head speed comparison (`16K`–`256K`, MTP and no-MTP) with charts and caveats
- [Community Benchmark: Tesla P100-SXM2 16 GB](#community-benchmark-tesla-p100-sxm2-16-gb) — Independent Qwen4 `IQ3_XXS` test comparing official vs fork builds
- [Consolidated P100 Results and 1-Hour Endurance](#consolidated-p100-results-and-1-hour-endurance) — Summary charts, `106K`/`212K` recall milestones, and live OpenCode endurance
- [Documentation and Guides](#documentation-and-guides) — Task-oriented map for building, CLI, kernels, releases, and contributing
- [Credits and Licenses](#credits-and-licenses) — Upstream projects, MIT vs MITNC-1.0 boundaries, and notices

> **Note:** **Multi-GPU has not been tested on this P100 fork.** All fork benchmarks below are single-GPU runs.

---

## Official Strata vs P100 Fork (2027-01-01)

Speed-only comparison between unmodified official **Strata `v0.2.41`** and the **P100 fork** on the same GPU (no accuracy, recall, or quality results in this report).

**Setup:** Tesla P100 PCIe 16 GB · stock NVIDIA driver `580.196.11` · `250 W` power limit · Qwen4-35B-A3B `IQ2_S` · `--kv int8` · `256K` context · `1,024` generated tokens per run · start temp `63–64 °C` · MTP `spec 4` (median of 3 interleaved runs per arm) · without MTP: 1 run per case.

![Prefill with MTP: official vs fork](docs/official-vs-fork-2027-01-01/charts/en/prefill_mtp.png)

![Decode with MTP: official vs fork](docs/official-vs-fork-2027-01-01/charts/en/decode_mtp.png)

### With MTP (median of 3 runs, tok/s)

| Context | Official prefill | Fork prefill | Prefill gain | Official decode | Fork decode | Decode gain |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 686.8 | 998.1 | +45.3% | 77.8 | 102.1 | +31.2% |
| 40K | 682.6 | 1,022.8 | +49.8% | 70.0 | 91.7 | +30.9% |
| 223K (85%) | 527.1 | 954.0 | +81.0% | 61.0 | 84.2 | +38.0% |
| 256K | 511.3 | 950.9 | +86.0% | 61.5 | 86.8 | +41.1% |

<details>
<summary><strong>Without MTP (1 run, tok/s) and no-MTP charts</strong></summary>

| Context | Official prefill | Fork prefill | Prefill gain | Official decode | Fork decode | Decode gain |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 694.6 | 1,002.7 | +44.4% | 55.2 | 69.5 | +25.9% |
| 40K | 684.9 | 1,034.4 | +51.0% | 54.6 | 67.6 | +23.6% |
| 223K (85%) | 530.5 | 964.8 | +81.9% | 47.5 | 62.6 | +31.9% |
| 256K | 512.2 | 953.7 | +86.2% | 46.5 | 62.3 | +34.0% |

No-MTP charts: [prefill PNG](docs/official-vs-fork-2027-01-01/charts/en/prefill_nomtp.png) ([SVG](docs/official-vs-fork-2027-01-01/charts/en/prefill_nomtp.svg)) · [decode PNG](docs/official-vs-fork-2027-01-01/charts/en/decode_nomtp.png) ([SVG](docs/official-vs-fork-2027-01-01/charts/en/decode_nomtp.svg)) · With-MTP SVGs: [prefill SVG](docs/official-vs-fork-2027-01-01/charts/en/prefill_mtp.svg) · [decode SVG](docs/official-vs-fork-2027-01-01/charts/en/decode_mtp.svg)

</details>

**Key caveats:**
- **Thermal throttling:** `223K` and `256K` runs reached `80 °C` with thermal throttling on both builds; `40K` reached `80 °C` with throttling only on official (holds with and without MTP).
- **Power limit:** the `250 W` cap was hit in 20 runs (16 official, 4 fork).
- **Experts via `mmap`:** every valid run used `experts via mmap` due to limited free host RAM.
- **Re-runs & prior 16K test:** 8 initial no-MTP runs exited with `rc=2` (< 1 s) and were each re-run once (`nomtp2_r1` in the CSV). Compared with the earlier 128-token run (`115 tok/s` fork decode), token count (`128` → `1,024`), MTP acceptance (`0.838` → `0.623`), and start temp (`63` → `64 °C`) all changed together, so the cause is not verified.

Full report & data: [`REPORT.md`](docs/official-vs-fork-2027-01-01/REPORT.md) · [`results-speed.csv`](docs/official-vs-fork-2027-01-01/results-speed.csv) · [Earlier 128-token summary](docs/OFFICIAL_VS_FORK_SUMMARY.md) · [Earlier 128-token full report](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.md)

---

## Community Benchmark: Tesla P100-SXM2 16 GB

Reported by **Gabriel (SoccerFire)** on `2027-01-01`: comparing official Strata vs fork on **1× Tesla P100-SXM2-16GB** (`300 W` power limit, AMD Ryzen 5 4600G, `~46.4 GiB` RAM, driver `580.196.11`, CUDA `13.0`, engine `0.1.93`) with **Qwen4-35B-A3B GSQ-RCO `IQ3_XXS`** (`trunk40` view).

Values are the **median of round medians** (with min–max range across round medians): official aggregates `1-oficial`, `4-oficial`, and `5-oficial` (`1-oficial-validacao` is kept in the repo outside the aggregate); fork aggregates `2-fork`, `3-fork`, and `6-fork`.

| Metric | Official (`1-oficial` + `4` + `5`) | Fork (`2` + `3` + `6`) | Fork / official |
| --- | ---: | ---: | ---: |
| Short prompt tok/s | 104.9 (103.2–106.6) | 126.1 (121.3–126.7) | **1.20x** |
| Short decode tok/s | 72.9 (72.7–73.2) | 93.2 (92.9–93.3) | **1.28x** |
| 4K prompt tok/s | 669.0 (668.5–669.2) | 965.2 (960.7–965.8) | **1.44x** |
| 4K decode tok/s | 66.6 (65.7–66.6) | 99.0 (98.1–99.4) | **1.49x** |
| 16K prompt tok/s | 682.0 (681.9–682.2) | 1006.4 (1004.7–1007.6) | **1.48x** |
| 16K decode tok/s | 67.4 (67.2–67.7) | 93.0 (92.6–95.7) | **1.38x** |

TTFT improved by 18–32% (`0.82x` short, `0.69x` 4K, `0.68x` 16K).

**Notes and caveats:**
- **Non-standard draft protocol:** ran `strata bench run` with draft profile `strata-qwen38-thinking-v1-draft.1` (`thinking` on, `xhigh`) on a Qwen4 model; all 9 performance requests hit the output cap while reasoning.
- **Sanity checks:** `10/12` on all 7 rounds (`instruction 3/4`, `retrieval 3/4`, `tool call 4/4`); every failure was a Markdown formatting difference (code fence or bold) with the correct value — no wrong values.
- **Commit-recording note:** every `results.json` file — **including the three fork rounds** — records `strata_commit` `b931c30634583e5db46bb8ef95433b13d588c249`. The fork's actual commit (`d4753b5`) was supplied by the tester and is **not verified by the delivered files**.

Full report & raw JSON/JSONL: [`docs/bench-results/2027-01-01-community-p100-sxm2-qwen4-gsq-rco/README.md`](docs/bench-results/2027-01-01-community-p100-sxm2-qwen4-gsq-rco/README.md)

---

## Consolidated P100 Results and 1-Hour Endurance

These earlier validation milestones ran on **Tesla P100 PCIe 16 GB** (`Xeon E5-1650 v3`, `X99-XD4`, `16 GB` host RAM, CUDA 12.8 `q4_lite`) using the experimental out-of-tree Rust kernel module (`nvidia_rs`, reporting `580.178.04`, local build `e04548fff` with SoftCeiling patches) at a **`210 W` power cap** and **`80 °C` ceiling**. Zero manual kernel switches were set on `0.2.41`.

![Tesla P100 Consolidated Benchmark and 1-Hour Endurance Summary](docs/media/p100-optmus-0241-final-summary.png)

<details>
<summary><strong>Plain-language summary chart (EN)</strong></summary>

![Plain-Language Summary — Tesla P100](docs/media/p100-optmus-0241-final-summary-simple.png)

</details>

| Validated milestone (`0.2.41` defaults) | Prefill (tok/s) | Decode (tok/s) | Peak VRAM | Key outcome / caveat |
| --- | ---: | ---: | ---: | --- |
| **16K `IQ3_XXS`** (`15,999` tok, `--kv int8 --spec 4`) | **932.85** (+40.2% vs upstr. `0.2.38`) | **110.83** (+36.9%) | 15,070 MiB | `10,240/10,240` experts · 128/128 greedy parity vs fork `0.2.38` · 0 Xids |
| **16K `IQ2_S`** (`15,999` tok, 3× median, `--kv int8 --spec 4`) | **942.62** (+43.1% vs `0.2.38`) | **119.01** (+34.2%) | 14,232 MiB | `-694 MiB` VRAM, `-4 °C` pk, `-26.9 W` avg · 10,240/10,240 experts |
| **106K *Frankenstein*** (`106,002` tok, `IQ2_S` + CPU vision, `--kv q4_0`) | **467.6** (+31.5% vs `0.2.38`) | **46.7** (+30.8%) | 13,524 MiB | **5/5 recall** (final sentence verbatim) · `-820 MiB` VRAM · single runs (`55` vs `69 °C` start) |
| **212K / 256K `INT8`** (`211,848` tok, 81% ctx, `IQ2_S` + CPU vision) | **512.9** (413.1 s) | **61.9** | 14,170 MiB | **9/9 exact verbatim recall** · `91.1 W` avg · `2.58 GiB` pinned RAM, `12,921 MiB` pk swap, `18.3 GB` disk read · 0 Xids |
| **1-hour agentic endurance** (`IQ3_XXS`, `3,715 s` @ 1 Hz) | **404.7** avg (`822.7` T1 cold) | **50.3** avg (42.5–90.4) | 15,596 MiB med | **61.9 min · 78 turns · 123,251 tok** · peak `122,763` tok in-flight · `74.6%` MTP · `75 °C` med / `77 °C` max (`544 MHz` SM passive ceiling) · **0 Xids** |

A separate **2026-12-31 stock-driver matrix** (`580.196.11`, `250.00 W`, `IQ2_S`, `--kv int8`, `128` new tokens, `n=1`) measured **16K `946.65` / `114.83`**, **40K `932.87` / `115.94`**, **223K `890.39` / `114.34`**, and **256K `879.42` / `118.85` tok/s** prefill / decode; there is no explanation for the difference versus the earlier `nvidia_rs` figures.

Read more: [`docs/P100_RESULTS.md`](docs/P100_RESULTS.md) · [`docs/P100_BENCHMARKS.md`](docs/P100_BENCHMARKS.md) · [`docs/P100_STOCK_DRIVER_2026-12-31.md`](docs/P100_STOCK_DRIVER_2026-12-31.md) · [`docs/P100_STATUS.md`](docs/P100_STATUS.md)

---

## Documentation and Guides

Use this table to jump straight to what you need:

| What you want to do | Primary docs |
| --- | --- |
| **Start & Build** | [About](docs/ABOUT.md) · [Status & test bed](docs/P100_STATUS.md) · [Build for `sm_60`](docs/BUILDING.md) · [Native CLI (`strata-optmus`)](docs/CLI_NATIVE.md) · [Arch Linux package](packaging/arch/README.md) |
| **Benchmarks & Data** | [Official vs fork 2027-01-01](docs/official-vs-fork-2027-01-01/REPORT.md) · [Community P100-SXM2](docs/bench-results/2027-01-01-community-p100-sxm2-qwen4-gsq-rco/README.md) · [Measured results](docs/P100_RESULTS.md) · [Detailed benchmarks](docs/P100_BENCHMARKS.md) · [Stock driver matrix](docs/P100_STOCK_DRIVER_2026-12-31.md) |
| **Kernels & Hardware** | [Features & GP100 defaults](docs/FEATURES.md) · [DP4A `sm_60` check (PT-BR)](docs/research/p100-dp4a-verificacao.md) · [Router `256×8` check (PT-BR)](docs/research/p100-router-verificacao.md) · [Multi-GPU guide (upstream, **untested on P100 fork**)](docs/MULTI_GPU.md) |
| **Releases & Licensing** | [`v0.2.41-p100-optmus-1`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/releases/tag/v0.2.41-p100-optmus-1) · [`p100-optmus-0235-mit` branch](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0235-mit) · [`LICENSE`](LICENSE) · [`P100-STRATA-SPECIAL-KERNELS.txt`](notices/P100-STRATA-SPECIAL-KERNELS.txt) |
| **Agent Rules & Contributing** | [`AGENTS.md`](AGENTS.md#p100-fork-rules-for-agents) (mandatory `rea` checks & MITNC-1.0 rules) · [`CLAUDE.md`](CLAUDE.md) · [Contributing](.github/CONTRIBUTING.md) · [Roadmap](docs/ROADMAP.md) |

<details>
<summary><strong>More docs, earlier reports, upstream references, and license notices</strong></summary>

- **CLI & roadmap:** [Full CLI reference (`CLI-OPTMUS.md`)](docs/CLI-OPTMUS.md) · [Roadmap](docs/ROADMAP.md)
- **Earlier 128-token comparisons:** [Official vs fork summary](docs/OFFICIAL_VS_FORK_SUMMARY.md) · [Official vs fork full report (SHA-256 hashes & DMA counts)](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.md)
- **Upstream guides & community index:** [Upstream Strata README](UPSTREAM_README.md) · [Upstream docs index](docs/README.md) · [Older GPUs (experimental)](docs/OLDER_GPUS.md) · [Community benchmark guide](docs/COMMUNITY_BENCHMARKS.md) · [Community benchmark index](docs/bench-results/COMMUNITY.md)
- **Third-party license notices:** [`notices/QR0N-P100-STRATA.txt`](notices/QR0N-P100-STRATA.txt) · [`notices/QWEN4-35B-A3B-APACHE-2.0.txt`](notices/QWEN4-35B-A3B-APACHE-2.0.txt) · [`notices/DFLASH2-TJM8874-MIT.txt`](notices/DFLASH2-TJM8874-MIT.txt) · [`notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt`](notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt)

</details>

---

## Credits and Licenses

Upstream [Strata](https://github.com/Niko1221/Strata) and [qr0n/p100-strata](https://github.com/qr0n/p100-strata) are open-source software under the MIT License. Material ported from [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels) is not uniformly under one license: portions taken through upstream commit `eb3d2e474` (before `86d5528`) remain under the MIT License, while portions taken from commit `511a175` onward (after the upstream license change at `86d5528`) follow the MIT + NO CLAUDE License (MITNC-1.0). MITNC-1.0 is not classified as open-source under the Open Source Initiative definition. Both license texts are preserved in `notices/P100-STRATA-SPECIAL-KERNELS.txt`.

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — upstream inference engine (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — Pascal `sm_60` kernels, NVFP4, and NemoChonk P100 code (MIT for `eb3d2e474` ports; MITNC-1.0 for ports from `511a175` / `86d5528` onward — see `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — `HFMA2` gate/up backend for P100 (MIT — see `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — additional `sm_60` prefill, Q8, HC, and MTP optimizations

All original copyright and license notices are preserved.

> Note: This is an independent fork and is not affiliated with or endorsed by upstream Strata.
