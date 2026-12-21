# Arch Linux Package (`strata-optmus-git`)

Installs:
- `/usr/bin/strata-optmus` (native C++17 CLI, no CUDA runtime dependency)
- `/usr/bin/strata-optmus-engine` (launcher wrapper; **does not replace** `/usr/bin/strata`)
- `/usr/lib/strata-optmus/strata-optmus-engine` (real engine binary when built with CUDA 12.x)
- `/usr/lib/strata-optmus/strata-gguf` (GGUF utility)
- `/usr/share/strata-optmus/terminal/` (reused `server.py` OpenAI-compatible server modules)
- `/usr/share/strata-optmus/config.example.toml`
- Bash and Fish shell completions
- MIT license and attribution notices under `/usr/share/licenses/strata-optmus-git/`

## Install

```bash
cd packaging/arch
makepkg -si
```

### Build options (environment variables)

- `STRATA_OPTMUS_CUDA=auto` (default): enables CUDA `sm_60` automatically **only** if a CUDA 12.x toolkit is found (`/opt/cuda-12.8`, `$CUDA_HOME`, `/opt/cuda`). CUDA 13+ is skipped because it dropped `sm_60`.
- `STRATA_OPTMUS_CUDA=on`: require CUDA 12.x and fail if absent.
- `STRATA_OPTMUS_CUDA=off`: force CPU-only CLI build.
- `STRATA_OPTMUS_GEOMETRY=q4_lite` (default): compiled model geometry.
- `STRATA_OPTMUS_JOBS=2` (default): parallel build jobs (conservative for 16 GB RAM).
- `STRATA_OPTMUS_PORTABLE=on` (default): CPU code built for an AVX2 baseline (`-DSTRATA_PORTABLE=ON`), so the package works on any x86-64 CPU with AVX2. `off` builds with `-march=native` for this machine only (SIGILL on an older CPU; never distribute such a build).
- `STRATA_BUILD_NEMOCHONK_P100=ON`: also build optional standalone `strata-nemochonk-p100`.

Example forcing CUDA 12.8:

```bash
CUDA_HOME=/opt/cuda-12.8 STRATA_OPTMUS_CUDA=on STRATA_OPTMUS_JOBS=2 makepkg -si
```

## Update

```bash
cd packaging/arch
makepkg -si --noconfirm
```

## Remove

```bash
sudo pacman -Rns strata-optmus-git
```

User configs in `~/.config/strata-optmus/`, logs/state in `~/.local/state/strata-optmus/`, and caches in `~/.cache/strata-optmus/` are untouched by package upgrades or removal.


## Runtime requirements of the CUDA engine

`depends` is static (CPU-only CLI). The CUDA engine additionally needs, at run time:

- `libcuda.so.1` from the NVIDIA driver (`pacman -S nvidia-utils`, optional dependency);
- `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12` from a **CUDA 12.x toolkit under `/opt/cuda-12.x`**. No Arch package provides it (the repository `cuda` is 13.x, which cannot run sm_60 code), so it is a manual prerequisite. The engine is linked with RUNPATH `/opt/cuda-12.8/lib64`; the `strata-optmus-engine` wrapper also prepends every `/opt/cuda-12.*/lib64`.

The wrapper checks the engine with `ldd` and exits with status 3 naming the missing libraries instead of a bare loader error. Building the CUDA engine needs `gcc14` (a makedepend), because nvcc 12.8 rejects GCC 15+. `gcc14` is not in the official Arch repositories: it comes from the AUR or chaotic-aur, so install it first (it is required by the PKGBUILD even for a CPU-only build). The wrapper keeps your own `LD_LIBRARY_PATH` first and only appends the CUDA 12.x library directories.
