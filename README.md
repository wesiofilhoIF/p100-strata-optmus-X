# p100-strata-optmus-X

An opt-in **Tesla P100 (`sm_60`)** fork of [Strata](https://github.com/Niko1221/Strata) (based on `v0.2.35`), bringing together community Pascal optimizations into a single clean, switch-gated codebase.

> **Status: tested on a real Tesla P100 PCIe 16 GB (2026-12-28).** The tests and numbers are for the v0.2.41 port on branch [`p100-optmus-0241-special-mitnc`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0241-special-mitnc) ([docs/P100_BENCHMARKS.md](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/P100_BENCHMARKS.md) on that branch), not for the code on this `main` branch. Hardware used: Tesla P100 PCIe 16 GB (210 W power cap, 80 °C SoftCeiling), 16 GB host RAM, CUDA 12.8, `q4_lite` build. Kernel driver: the 2026-12-28 runs do not record which driver was active. Logs from 2026-12-26 on the same host show the experimental out-of-tree NVDriver (`nvidia_rs`, fork `dcr000/nvdriver`, commit `d86decdd`, reporting 580.178.04) loaded; the default boot driver is NVIDIA's stock 580.196.11. Example, one run each: Qwen4 IQ2_S 106K with CPU vision, fork 0.2.38 → 0.2.41: prefill 355.7 → 467.6 tok/s, decode 35.7 → 46.7 tok/s.

---

## About this project

The main goal is to run **Qwen4 35B A3B ISTA (`IQ3_XXS`, INT8 KV cache)** well on a **Tesla P100 PCIe 16 GB** paired with a 16 GB RAM host.

Pascal (`sm_60`) lacks Tensor Cores and `dp4a`, so the usual GPU fast paths don't apply — instead, it shines with **FP16 / `HFMA2`** and `XMAD`-based integer math. Rather than reinventing everything from scratch, this repo merges the best publicly available `sm_60` ideas and kernels from across the community into one place, while keeping **every single optimization strictly opt-in** via environment variables (with all flags off, behavior matches upstream Strata).

### Built with AI collaboration

This merge and integration effort was put together using **Claude**, **ChatGPT**, **OpenCode**, and **Antigravity** — porting patches across upstream versions, resolving conflicts, auditing diffs, fixing test/portability issues, and keeping everything documented and reproducible and then testing it on a real Tesla P100. The v0.2.41 port with those results is on its own branch, `p100-optmus-0241-special-mitnc`.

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
- [ ] Publish only after the owner confirms the licence of the ported Special kernels and decides about the large `docs/media` and `docs/bench-results` files
- [x] Hardware arrival (Tesla P100 PCIe 16 GB): arrived and used for the v0.2.41 branch, not for the code on `main`
- [ ] Parity & correctness testing on GPU (every opt-in flag vs. stock baseline): some greedy parity runs are done on the v0.2.41 branch; the full matrix is not
- [ ] Real benchmarks (prefill / decode / VRAM / host RAM) and tuning: first benchmarks are on the v0.2.41 branch; tuning is still open

---

## Credits & Licenses

This repository builds on MIT-licensed open-source work:

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — upstream inference engine (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — Pascal `sm_60` kernels, NVFP4, and NemoChonk P100 code (MIT — see `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — `HFMA2` gate/up backend for P100 (MIT — see `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — additional `sm_60` prefill, Q8, HC, and MTP optimizations

All original copyright and license notices are preserved.

> Note: This is an independent fork and is not affiliated with or endorsed by upstream Strata.
