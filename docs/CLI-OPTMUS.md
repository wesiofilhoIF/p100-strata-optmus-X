# P100 Strata Optmus X — Native CLI (`strata-optmus`)

Native C++17 CLI and lifecycle manager for the Tesla P100 (`sm_60`) opt-in fork of Strata.

- **CLI command:** `strata-optmus`
- **Engine command / wrapper:** `strata-optmus-engine` (installs the real engine under `/usr/lib/strata-optmus/strata-optmus-engine` so it **never overwrites** upstream `/usr/bin/strata`)
- **Zero CUDA linking in CLI:** `strata-optmus` links only against `libc`, `libstdc++`, `libm`, `pthread`, and `dl`, so it runs cleanly on machines without NVIDIA drivers or GPUs.

> **Hardware validation status:** Core `sm_60` GP100 defaults and `q4_lite` (`IQ3_XXS` and `IQ2_S`) workloads have been validated on a physical Tesla P100 PCIe 16 GB (see [docs/P100_BENCHMARKS.md](P100_BENCHMARKS.md)). Optional targets not yet benchmarked on GPU (e.g. `strata-nemochonk-p100` / `--dflash2`) remain marked untested.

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
| `strata-optmus launch` | Start managed server/engine/nemochonk instance | `--profile`, `--mode`, `--kernel`, `--model`, `--context`, `--kv`, `--host`, `--port`, `--foreground`, `--background`, `--dry-run`, `--json`, `-- <extra>` |
| `strata-optmus stop` | Stop verified managed instance (never uses `killall`/`pkill`) | `--timeout`, `--force`, `--dry-run`, `--json` |
| `strata-optmus status` | Show managed state, verified PID, RSS, bind address, GPU, RAM, and hub port `20120` | `--json` |
| `strata-optmus doctor` | Diagnose CPU, RAM, GPU/driver, `libcuda.so.1`, CUDA 12.x `sm_60` toolkit, binaries, Python deps, config, and port `20120` | `--strict`, `--json` |
| `strata-optmus benchmark` | Run the engine (or NemoChonk / a dedicated CPU bench binary) and report only what it prints; never fabricates metrics | `--suite engine\|nemochonk\|cpu`, `--model`, `--kernel`, `--tokens`, `--tokens-file`, `--pp`, `--tg`, `--repeats`, `--context`, `--kv`, `--timeout`, `--engine-bin`, `--cpu-bench-bin`, `--allow-no-gpu`, `--save`, `--dry-run`, `--json` |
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

### `launch` modes

| Mode | Needs | Lifetime |
|---|---|---|
| `server` (default) | nothing besides the model | background, managed (`status` / `stop` / `logs`) |
| `engine` | token input after `--`: `--tokens CSV` **or** `--tokens-file F` (exactly one), or `--serve` | **foreground** by default, so output and the exit status reach you; `--background` makes it managed like the server |
| `nemochonk` | the NemoChonk binary | as `server` |

`launch --mode engine` validates this before anything is started: without tokens (and without `--serve`) it exits `2` with the
example `strata-optmus launch --mode engine --model M.gguf --kernel xmad -- --tokens 1,2,3,4 --max-new 32`. It also rejects
a non-positive `--max-new`, a prompt that does not fit `--context`, and flags that `launch` controls itself
(`--native`, `--max-context`, `--kv`, `--pack`, `--gpu`) when they are repeated after `--`.

### `benchmark` semantics

- The child process starts from a **clean baseline**: every experimental P100 `STRATA_*` switch is removed from its environment, then
  `--kernel xmad|hfma2` sets `STRATA_IQ_SM60_IMPL`. `--kernel default` is the stock path. The effective kernel and the environment
  applied are recorded in the report, so a result can be reproduced.
- `--pp 512,2048` runs one engine process per synthetic prefill length (deterministic token ids), `--tg N` is `--max-new`, and
  `--repeats N` (1..100) repeats each run; the report gives mean/min/max/stddev over the repeats. `--pp` cannot be combined with
  `--tokens` / `--tokens-file`.
- Numbers are parsed from the engine's own `--stats` output (prefill/decode tok/s, time to first token) and peak RSS comes from
  `wait4`. **VRAM is not sampled and is reported as `null`.** A run whose output has no parseable metrics is marked
  `no_metrics`, not given invented numbers.
- Without an NVIDIA GPU the command exits `5` unless `--allow-no-gpu` is given; the report then records `gpu_available=false`.
- `--suite cpu` needs an explicit `--cpu-bench-bin`. The functional `strata_optmus_*_test` binaries are refused: a unit test is
  not a performance benchmark.
- `strata_optmus_benchmark_test` covers all of this offline with a stub engine. It proves the plumbing (environment, argv, parsing,
  failure handling), **not** any P100 performance.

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

All of these directories are created `0700` and owned by you; the files in them (`config.toml`, `instance.json`, `runconfig.json`,
the log, benchmark prompt files) are written `0600`. `setup` tightens directories and files created by older versions, and `doctor`
reports a `private_files` warning when any of them is readable by other users. See [Security model](#security-model).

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

## Security model

- **Files**: written atomically (temporary file created with `O_EXCL|O_NOFOLLOW`, `fsync`, `rename`, directory `fsync`) with an exact mode
  (`0600`) regardless of `umask`. A symbolic link or non-regular file at a managed path (`config.toml`, `instance.json`,
  `runconfig.json`, the log) is **refused**, never replaced or written through; `logs --clear` refuses a symlinked log.
- **Directories**: config, state, logs and cache are `0700`; an existing directory must belong to the current user (a symlink to such a
  directory, for example a log directory on a larger disk, is accepted).
- **API key**: `server.api_key` lives in `config.toml` (`0600`). When the server is launched the key is passed through the environment
  variable `STRATA_API_KEY` (which `server.py` reads), **not** on the command line, so it does not show up in `ps` for other users, and it
  is **not** written to `runconfig.json`; neither is a credential-looking variable (`*API_KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*`)
  that happens to be exported in your shell, although the server still inherits it as usual. `launch --dry-run`, `launch --json`, `config show` and `config show --json` print it as
  `<redacted>`; `config get server.api_key` prints it because you asked for it explicitly. Prefer
  `strata-optmus config set server.api_key ...` to `launch --api-key ...`, since the latter is visible in the process list of the CLI itself
  for the duration of the command.
- **Log file**: opened `O_NOFOLLOW`; an older world-readable log of yours is tightened to `0600`. The launch is refused if the log belongs to
  another user or cannot be restricted (a filesystem without permission bits), rather than writing server output into a readable file.
- **Deliberate limits** (they can surprise): (1) a `config.toml` that is a symlink, for example into a dotfiles repository, can be read but
  `config set` refuses to write it (it would replace the link): point `XDG_CONFIG_HOME` at the real location or edit the target; (2) running
  under `sudo` against a directory owned by another user is refused; (3) the checks on a path are not atomic with the later write, so a
  process **running as the same user** that swaps a parent directory for a symlink in that window can redirect a write. That is not a
  boundary (the same user can already read the key), and another user cannot do it because the directories are `0700` and owned by you;
  (4) on a filesystem that rejects `chmod` (some FAT/exFAT/network mounts) managed files cannot be created and the command fails with an error.
- **Processes**: see [Process Safety](#process-safety). The listening address defaults to `127.0.0.1`.
- Covered by `strata_optmus_security_test` and the C++ checks in `strata_optmus_cli_test`; both also run under ASan/UBSan
  (`p100-optmus-cpu-san`).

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
- `p100-optmus-cpu-san`: the same CPU tree built with `-fsanitize=address,undefined` (UBSan aborts on the first finding). Unlike
  `p100-optmus-cpu`, it builds **every** CPU target and test of the engine (~600 steps, 10-15 minutes with `-j2`):
  `cmake --preset p100-optmus-cpu-san && cmake --build --preset p100-optmus-cpu-san && ctest --preset p100-optmus-cpu-san`.

---

## Day-1 P100 Parity Matrix (`tools/p100_parity_matrix.py`)

When validating FP16/`HFMA2`/`XMAD` switches on a physical Tesla P100, run the parity matrix to compare each isolated opt-in switch against the clean baseline. Tokens, logits, logs, errors and performance are kept apart: generated token ids are compared **exactly** (first divergent position reported), `--dump-logits` files (binary `int32 n_vocab, int32 n_rows, float32 rows`) are compared by max absolute difference / argmax mismatches / shape / non-finite values against `--logit-tol` (default `1e-2` is an **uncalibrated placeholder**: calibrate it from the `baseline_repeat` case on the P100 before trusting a PASS), logs are only scanned for NaN/Inf, and tok/s is informational and never decides pass/fail. With a stub engine the matrix proves the runner, not the hardware:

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
