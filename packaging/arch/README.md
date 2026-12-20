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
