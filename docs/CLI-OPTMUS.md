# P100 Strata Optmus X — Native CLI (`strata-optmus`)

Native C++17 CLI and lifecycle manager for the Tesla P100 (`sm_60`) opt-in fork of Strata.

- **CLI command:** `strata-optmus`
- **Engine command / wrapper:** `strata-optmus-engine` (installs the real engine under `/usr/lib/strata-optmus/strata-optmus-engine` so it **never overwrites** upstream `/usr/bin/strata`)
- **Zero CUDA linking in CLI:** `strata-optmus` links only against `libc`, `libstdc++`, `libm`, `pthread`, and `dl`, so it runs cleanly on machines without NVIDIA drivers or GPUs.

> **Hardware validation status:** No physical Tesla P100 is present on the development host. All GPU kernels, benchmarks, and 256K+Q4 context targets remain **unvalidated on P100 hardware** until testing on the card. Do not treat preset names or opt-in switches as measured performance claims.

---

## Architecture

- `engine/src/optmus_cli/`: Native C++17 CLI modules (`cli_types`, `json_util`, `xdg_paths`, `config`, `hardware`, `engine_resolver`, `process_mgr`, `commands`, `main`).
- `packaging/bin/strata-optmus-engine.in`: Configured shell wrapper that prepends CUDA 12.x libraries (e.g. `/opt/cuda-12.8/lib64`) when present and forwards to `/usr/lib/strata-optmus/strata-optmus-engine`.
- `engine/cmake/strata_optmus.cmake`: CMake build, `COMPONENT optmus` install rules, and CTest registration.
- `terminal/serve/server.py`: Reused upstream OpenAI-compatible HTTP server (not duplicated).
- `packaging/arch/PKGBUILD`: Arch Linux package `strata-optmus-git`.
- `packaging/completions/`: Bash and Fish shell completions.

---

## Commands

| Command | Purpose | Key flags |
|---|---|---|
| `strata-optmus setup` | Validate environment and optionally create XDG dirs & `config.toml` | `--write-config`, `--force`, `--dry-run`, `--json` |
| `strata-optmus launch` | Start managed server/engine/nemochonk instance | `--profile`, `--mode`, `--kernel`, `--model`, `--context`, `--kv`, `--host`, `--port`, `--foreground`, `--dry-run`, `--json`, `-- <extra>` |
| `strata-optmus stop` | Stop verified managed instance (never uses `killall`/`pkill`) | `--timeout`, `--force`, `--dry-run`, `--json` |
| `strata-optmus status` | Show managed state, verified PID, RSS, bind address, GPU, RAM, and hub port `20120` | `--json` |
| `strata-optmus doctor` | Diagnose CPU, RAM, GPU/driver, `libcuda.so.1`, CUDA 12.x `sm_60` toolkit, binaries, Python deps, config, and port `20120` | `--strict`, `--json` |
| `strata-optmus benchmark` | Run reproducible CPU benchmark or GPU benchmark plan (never fabricates GPU metrics) | `--suite cpu\|engine\|nemochonk`, `--model`, `--kernel`, `--pp`, `--tg`, `--repeats`, `--save`, `--dry-run`, `--json` |
| `strata-optmus config` | Manage persistent TOML configuration | `show`, `get`, `set`, `unset`, `validate`, `init`, `keys`, `path` |
| `strata-optmus logs` | Read, follow, or truncate managed instance logs | `-n/--lines`, `-f/--follow`, `--path`, `--clear`, `--dry-run` |
| `strata-optmus version` | Print CLI version, base Strata version, commit, backend, and compiled geometry | `--json` |
| `strata-optmus completion` | Generate shell completions | `bash`, `fish` |
| `strata-optmus --help` | Full help (also `strata-optmus <cmd> --help`) | |

### Exit Codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Runtime error |
| `2` | Invalid CLI usage or configuration validation error |
| `3` | Missing dependency / engine binary |
| `4` | Process state error (already running, port busy, unverified PID refused) |
| `5` | Hardware unavailable (e.g. GPU benchmark requested without active NVIDIA GPU) |
| `6` | Diagnostic check failed (`doctor` failure or `--strict`) |

---

## P100 (`sm_60`) Opt-In Flags Mapping

All experimental optimizations are **OFF by default**. Explicit CLI flags always override shell `STRATA_*` env vars, which override `config.toml`, which overrides preset defaults (`CLI > caller env > config > preset`).

| CLI Flag | Config Key (`[p100]`) | Real Engine Env Var | Value |
|---|---|---|---|
| `--kernel xmad` | `kernel = "xmad"` | `STRATA_IQ_SM60_IMPL` | `xmad` |
| `--kernel hfma2` | `kernel = "hfma2"` | `STRATA_IQ_SM60_IMPL` | `hfma2` |
| `--smem-grid 1\|2\|3` | `smem_grid` | `STRATA_IQ_SM60_SMEM_GRID` | `1`, `2`, or `3` (requires `xmad`) |
| `--smem-signs 1\|2\|3` | `smem_signs` | `STRATA_IQ_SM60_SMEM_SIGNS` | `1`, `2`, or `3` (requires `xmad`) |
| `--prefill-fast` | `prefill_fast` | `STRATA_P100_PREFILL_FAST` | `1` |
| `--half2-prefill` | `half2_prefill` | `STRATA_PF_H2_SM60` | `1` |
| `--hgemm-sm60 N` | `hgemm_sm60` | `STRATA_HGEMM_SM60` | `N` |
| `--attn-hfma2` | `attn_hfma2` | `STRATA_ATTN_SM60_HFMA2` | `1` |
| `--scores-hfma2` | `scores_hfma2` | `STRATA_SCORES_DX_HFMA2` | `1` |
| `--q8-hfma2` | `q8_hfma2` | `STRATA_Q8_SM60_HFMA2` | `1` |
| `--gr-q8` | `gr_q8_sm60` | `STRATA_GR_Q8_SM60` | `12` (exact value required by engine) |
| `--mtp-hc-q8` | `mtp_hc_q8` | `STRATA_MTP_HC_Q8` | `1` |
| `--mtp-penalty` | `mtp_penalty` | `STRATA_MTP_PENALTY` | `1` |
| `--mtp-penalty-temp F` | `mtp_penalty_temp` | `STRATA_MTP_PENALTY_TEMP` | `F` |
| `--df2-hfma2` | `df2_hfma2` | `STRATA_DF2_HFMA2` | `1` |
| `--df2-head-q4` | `df2_head_q4` | `STRATA_DF2_HEAD_Q4` | `1` |
| `--nvfp4-sm60 MODE` | `nvfp4_sm60` | `STRATA_NVFP4_SM60` | `1`, `gu`, `down`, or `dequant` (`flash_next` only) |
| `--nvfp4-avx2-packed` | `nvfp4_avx2_packed` | `STRATA_NVFP4_AVX2_PACKED` | `1` |
| `--kq256` | `kq256` | `STRATA_KQ256` | `1` |

---

## Target Hardware Profile (Conservative Defaults)

Designed for:
- **CPU:** Intel Xeon X99 (AVX2)
- **GPU:** NVIDIA Tesla P100 PCIe 16 GB (`sm_60`)
- **RAM:** 16 GB DDR4 + SSD/NVMe
- **OS:** Arch Linux (KDE Plasma / Fish)
- **Priority model:** `Qwen4-35B-A3B-GSQ-RCO ISTA IQ3_XXS`

Default conservative profile (`p100-conservative`):
- `context_size = 16384`
- `kv_cache = "int8"`
- `vram_reserve_mib = 768`
- `ram_keep_gib = 4.00`
- `resident_budget_gib = 6.00`
- `conversation_cache_mib = 1024`, `conversation_cache_slots = 2`
- `host = "127.0.0.1"`, `port = 8096`

> **256K context + KV `q4_0`:** You can test `--context 262144 --kv q4_0` once the P100 arrives, but it is a **validation target**, not a guarantee on 16 GB VRAM / 16 GB RAM.

---

## XDG Directories & Configuration

- Config: `${XDG_CONFIG_HOME:-~/.config}/strata-optmus/config.toml`
- State: `${XDG_STATE_HOME:-~/.local/state}/strata-optmus/instance.json`
- Server runconfig: `${XDG_STATE_HOME:-~/.local/state}/strata-optmus/runconfig.json`
- Logs: `${XDG_STATE_HOME:-~/.local/state}/strata-optmus/logs/strata-optmus.log`
- Cache / benchmarks: `${XDG_CACHE_HOME:-~/.cache}/strata-optmus/benchmarks/`

An annotated example lives at `packaging/config/config.example.toml` (installed to `/usr/share/strata-optmus/config.example.toml`).

---

## Local LLM Hub Integration (Port `20120`)

- `strata-optmus` defaults to `127.0.0.1:8096` and **never occupies port `20120` automatically** nor stops other services.
- `doctor` and `status` report whether port `20120` is listening, strictly read-only.
- If you explicitly pass `--port 20120`, a warning is emitted and launch still refuses if another process already listens on that port.

### Verified Endpoints (from `terminal/serve/server.py`)

When running in `--mode server`:
- `GET /v1/models` and `GET /v1/models/{model_id}`
- `GET /v1/status`, `GET /status`, `GET /props`, `GET /slots`, `GET /metrics`, `GET /metrics/prometheus`, `GET /v1/telemetry`
- `POST /v1/chat/completions` (OpenAI-compatible)
- `POST /v1/responses`
- `POST /v1/messages` and `POST /v1/messages/count_tokens` (Anthropic-compatible)
- `POST /completion`

---

## Process Safety

- `launch` verifies no other Optmus instance is already running, checks that the target TCP port is free, refuses running as root unless `--allow-root` is given, and records PID + `/proc/<pid>/stat` `starttime_ticks` + executable signature atomically in `instance.json`.
- `stop` verifies **both** `starttime_ticks` and `/proc/<pid>/cmdline` before sending `SIGTERM` (and re-verifies `starttime_ticks` before `SIGKILL` with `--force`). Stale or reused PIDs are cleaned from `instance.json` without sending any signal. Identity mismatches are refused with exit code `4`.

---

## Examples

```bash
# Inspect environment (works without GPU)
strata-optmus doctor --json

# Create default conservative config (no overwrite unless --force)
strata-optmus setup --write-config

# Preview XMAD launch with extra P100 flags (nothing started)
strata-optmus launch \
  --model /path/to/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf \
  --kernel xmad --smem-grid 3 --smem-signs 1 --gr-q8 --half2-prefill \
  --context 16384 --kv int8 --dry-run --json

# Launch with HFMA2 backend in direct engine mode, forwarding extra engine flags
strata-optmus launch \
  --mode engine \
  --model /path/to/model.gguf \
  --kernel hfma2 -- --stats --max-new 64

# Check managed status, tail logs, and stop cleanly
strata-optmus status --json
strata-optmus logs --lines 50
strata-optmus stop
```

---

## CMake Presets

Defined in `engine/CMakePresets.json`:

- `p100-optmus-cpu`: CPU-only native CLI (`strata-optmus`), `strata-gguf`, and offline tests (`ctest --preset p100-optmus-cpu`).
- `p100-sm60`: CUDA 12.8 + `g++-14` + `sm_60` + `q4_lite` (`cmake --preset p100-sm60 && cmake --build --preset p100-sm60`).

---

## Day-1 P100 Parity Matrix (`tools/p100_parity_matrix.py`)

When validating FP16/`HFMA2`/`XMAD` switches on a physical Tesla P100, run the parity matrix to compare each isolated opt-in switch against the clean baseline (checks exact output hash, NaN/Inf, and optional `--dump-logits` tolerance):

```bash
# List all matrix cases or preview without executing
python3 tools/p100_parity_matrix.py --list-cases
python3 tools/p100_parity_matrix.py --dry-run --json

# Run on physical Tesla P100
python3 tools/p100_parity_matrix.py \
  --engine strata-optmus-engine \
  --model /path/to/Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf \
  --tokens "1,2,3,4" --max-new 16 --kv int8 \
  --dump-logits --logit-tol 1e-2 \
  --json-out parity.json --markdown-out parity.md
```
