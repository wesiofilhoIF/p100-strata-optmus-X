# p100-strata-optmus-X

[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](README.pt-BR.md)

An opt-in **Tesla P100 (`sm_60`)** fork of [Strata](https://github.com/Niko1221/Strata) (based on `v0.2.35`), bringing together community Pascal optimizations into a single clean, switch-gated codebase.

> **Status: the `v0.2.41` branch is validated on real Tesla P100 hardware (2026-12-29); this `main` branch (`v0.2.35`) is not.**
>
> All GPU tests, numbers, and charts below come from the `v0.2.41` port on branch [`p100-optmus-0241-special-mitnc`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0241-special-mitnc) ([docs/P100_BENCHMARKS.md](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/P100_BENCHMARKS.md)), **not** from the opt-in `v0.2.35` code on this `main` branch.
>
> License note: this `main` branch (`v0.2.35`) carries only the MIT ports (through `eb3d2e474`). Branch `p100-optmus-0241-special-mitnc`, which produced these results, also includes MIT + NO CLAUDE (`MITNC-1.0`) code (from `511a175`), which is not OSI open source; see that branch's `notices/P100-STRATA-SPECIAL-KERNELS.txt`.
>
> Testbed: **Tesla P100 PCIe 16 GB**, `Intel Xeon E5-1650 v3`, `X99-XD4` motherboard, `16 GB` host RAM, `CUDA 12.8`, `q4_lite` build. The bullets below, except the stock-driver set, were measured on the experimental out-of-tree Rust NVDriver kernel module (`nvidia_rs`, reporting `580.178.04`; local build `e04548fff` with not-yet-published GP100 SoftCeiling patches) with NVIDIA `580.196.11` userspace, at a `210 W` power cap and an `80 °C` SoftCeiling. A later set, measured on 2026-12-31 on the stock NVIDIA kernel module `580.196.11` at `250.00 W`, is published on the same branch. There is no explanation for the difference versus the earlier figures. Single runs except 16K `IQ2_S` (median of 3 alternating unthrottled runs); all `%` gains compare strictly same-quant, apples-to-apples configs:
>
> - **16K `IQ3_XXS` (`15,999` tok, `--kv int8 --spec 4`):** **932.85 tok/s prefill (+40.2%) / 110.83 tok/s decode (+36.9%)** vs unthrottled upstream `0.2.38` (`10,240/10,240` experts resident; 128/128 greedy parity vs fork `0.2.38`; 53/128 common prefix vs upstream `0.2.38`, where 47 → 41 MTP rounds contribute to the +36.9% decode gain, ~+19% per round).
> - **16K `IQ2_S` (`15,999` tok, `--kv int8 --spec 4`, 3× alternating unthrottled median):** **942.62 tok/s prefill (+43.1%) / 119.01 tok/s decode (+34.2%)** (`-694 MiB` VRAM, `-4 °C` peak, `-26.9 W` avg / `-42.2 W` peak power vs unthrottled `0.2.38 IQ2_S`; one `0.2.38` run dipped to `1303 MHz` — `13 MHz` below the script's `1316 MHz` cutoff — and is included; excluding it gives `+42.8% / +34.9%`).
> - **106K *Frankenstein* (`106,002` tok, `IQ2_S` + CPU vision, `--kv q4_0 --spec 4`):** **467.6 tok/s prefill (+31.5%) / 46.7 tok/s decode (+30.8%)** (`-820 MiB` VRAM vs `0.2.38 IQ2_S`; `5/5` recall on both versions — 4 factual answers + exact verbatim final sentence; single runs, not temperature-matched: `0.2.38` started at `55 °C`, `0.2.41` at `69 °C`).
> - **256K `INT8` (`211,848` tok, `81%` of 256K, `IQ2_S` + CPU vision, `--kv int8 --kv-resident 65536 --spec 4`):** **512.9 tok/s prefill / 61.9 tok/s decode**, **9/9 exact verbatim recall** (`14,170 MiB` VRAM, `91.1 W` avg, `0` Xids). Prompt repeats *Frankenstein* twice + 3 planted needle blocks; host cost on the 16 GB RAM system: `2.58 GiB` pinned RAM for the INT8 KV cache, `12,921 MiB` peak swap (`12,276 MiB` already used at start), and `18.3 GB` disk read during the request.
> - **Stock driver `580.196.11`, `250.00 W` (2026-12-31, `IQ2_S`, `--kv int8`, n=1):** 16K **946.65 / 114.83**, 40K **932.87 / 115.94**, 223K **890.39 / 114.34**, 256K tokens **879.42 / 118.85** tok/s prefill / decode. There is no explanation for the difference versus the earlier figures. [docs/P100_STOCK_DRIVER_2026-12-31.md](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/P100_STOCK_DRIVER_2026-12-31.md).
> - **1-hour continuous live agentic endurance (`IQ3_XXS`, `3,715 s` @ `1 Hz` telemetry):** **78 turns**, **123,251 tokens** at **50.3 tok/s** weighted avg, peak **122,763 tokens in-flight (93.7% of 128K)**, `75 °C` median / `77 °C` max, `86.2 W` avg (`202.8 W` pk), SM clock held at `544 MHz` median by the driver's passive thermal control (starts `~72 °C`, `80 °C` limit; HBM2 remained at `715 MHz`), flat VRAM, **`0` NVIDIA Xids**.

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

The main goal is to run **Qwen4 35B A3B ISTA (`IQ3_XXS`, INT8 KV cache)** well on a **Tesla P100 PCIe 16 GB** paired with a 16 GB RAM host.

Pascal (`sm_60`) lacks Tensor Cores and `dp4a`, so the usual GPU fast paths don't apply — instead, it shines with **FP16 / `HFMA2`** and `XMAD`-based integer math. Rather than reinventing everything from scratch, this repo merges the best publicly available `sm_60` ideas and kernels from across the community into one place, while keeping **every single optimization strictly opt-in** via environment variables (with all flags off, behavior matches upstream Strata).

### Built with AI collaboration

This merge and integration effort was put together using **Claude**, **ChatGPT**, **OpenCode**, and **Antigravity** — porting patches across upstream versions, resolving conflicts, auditing diffs, fixing test/portability issues, and keeping everything documented and reproducible and then testing it on a real Tesla P100. The v0.2.41 port with those results is on its own branch, `p100-optmus-0241-special-mitnc`.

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

## Latest P100 Results (branch `p100-optmus-0241-special-mitnc`)

> The charts, report, and raw CSVs below were measured on branch [`p100-optmus-0241-special-mitnc`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0241-special-mitnc) (`v0.2.41` port), **not** on the opt-in `v0.2.35` code in this `main` branch.

![Tesla P100 Consolidated Benchmark & 1-Hour Endurance Summary (EN)](https://raw.githubusercontent.com/wesiofilhoIF/p100-strata-optmus-X/p100-optmus-0241-special-mitnc/docs/media/p100-optmus-0241-final-summary.png)

![Resumo Consolidado de Benchmarks e Resistência 1h — Tesla P100 (PT-BR)](https://raw.githubusercontent.com/wesiofilhoIF/p100-strata-optmus-X/p100-optmus-0241-special-mitnc/docs/media/p100-optmus-0241-final-summary-ptbr.png)

<details open>
<summary><strong>Plain-Language Summaries / Resumo para Leigos (PT-BR & EN)</strong></summary>

![Resumo para Leigos — Tesla P100 (PT-BR)](https://raw.githubusercontent.com/wesiofilhoIF/p100-strata-optmus-X/p100-optmus-0241-special-mitnc/docs/media/p100-optmus-0241-resumo-leigos-ptbr.png)

![Plain-Language Summary — Tesla P100 (EN)](https://raw.githubusercontent.com/wesiofilhoIF/p100-strata-optmus-X/p100-optmus-0241-special-mitnc/docs/media/p100-optmus-0241-final-summary-simple.png)

</details>

Full report & raw CSVs on `p100-optmus-0241-special-mitnc`: [docs/P100_BENCHMARKS.md](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/P100_BENCHMARKS.md) · [p100-optmus-0241-benchmarks.csv](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/data/p100-optmus-0241-benchmarks.csv) · [p100-iq3xxs-0241-1h-agentic-turns.csv](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/data/p100-iq3xxs-0241-1h-agentic-turns.csv) · [p100-iq3xxs-0241-1h-telemetry-1hz.csv](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/data/p100-iq3xxs-0241-1h-telemetry-1hz.csv).

---

## What's inside (vs. upstream Strata v0.2.35)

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

Equivalent explicit flags (if you want to customize paths or enable NemoChonk):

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

Add `-DSTRATA_BUILD_NEMOCHONK_P100=ON` only if you also want the standalone `strata-nemochonk-p100` target.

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

- [x] Port and rebase community `sm_60` kernels onto Strata `v0.2.35`
- [x] Compile `q4_lite` / `sm_60` with CUDA 12.8 and run CPU tests
- [x] Integrate optional NemoChonk P100 target and NVFP4 kernels
- [x] Test/UBSan cleanup of the CPU components: `ctest --preset p100-optmus-cpu-san` (ASan + UBSan, UBSan non-recoverable) passes 262/262 (252 run, 10 skipped for missing hardware such as AVX-512). Not covered: GPU code paths, which need CUDA and a Tesla P100
- [x] Snapshot sanitization scan of the tracked files at `HEAD` (token-shaped strings, private keys, personal paths): clean. The git history itself was not scanned
- [ ] Decide about the large `docs/media` and `docs/bench-results` files (Special-Kernels licence already confirmed on `p100-optmus-0241-special-mitnc`)
- [x] Hardware arrival (Tesla P100 PCIe 16 GB): arrived and used for the v0.2.41 branch, not for the code on `main`
- [ ] Parity & correctness testing on GPU (every opt-in flag vs. stock baseline): some greedy parity runs are done on the v0.2.41 branch; the full matrix is not
- [ ] Real benchmarks (prefill / decode / VRAM / host RAM) and tuning: first benchmarks are on the v0.2.41 branch; tuning is still open

---

## Credits & Licenses

This repository builds on MIT-licensed open-source work:

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — upstream inference engine (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — Pascal `sm_60` kernels, NVFP4, and NemoChonk P100 code (MIT on `main` through `eb3d2e474`; `p100-optmus-0241-special-mitnc` also includes MITNC-1.0 code from `511a175` — see `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — `HFMA2` gate/up backend for P100 (MIT — see `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — additional `sm_60` prefill, Q8, HC, and MTP optimizations

> License note: this `main` branch (`v0.2.35`) carries only the MIT ports (through `eb3d2e474`). Branch `p100-optmus-0241-special-mitnc`, which produced these results, also includes MIT + NO CLAUDE (`MITNC-1.0`) code (from `511a175`), which is not OSI open source; see that branch's `notices/P100-STRATA-SPECIAL-KERNELS.txt`.

All original copyright and license notices are preserved.

> Note: This is an independent fork and is not affiliated with or endorsed by upstream Strata.
