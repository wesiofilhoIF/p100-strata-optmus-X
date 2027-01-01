[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](CLI_NATIVE.pt-BR.md)

[← Back to the README](../README.md)
# Native CLI (`strata-optmus`) & Arch Linux Package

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

Full documentation: [`docs/CLI-OPTMUS.md`](CLI-OPTMUS.md) and [`packaging/arch/README.md`](../packaging/arch/README.md).
