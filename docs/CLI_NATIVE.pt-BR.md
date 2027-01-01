[![English](https://img.shields.io/badge/lang-English-blue)](CLI_NATIVE.md)

[← Voltar ao README](../README.pt-BR.md)
# CLI nativa (`strata-optmus`) e pacote Arch Linux

Este fork inclui uma CLI nativa em C++17 (`strata-optmus`) e um wrapper do engine (`strata-optmus-engine`) que não sobrescrevem o `/usr/bin/strata` do upstream, além de complementos Bash/Fish, gerenciamento de configuração XDG, controle seguro de ciclo de vida com verificação de PID e um `PKGBUILD` para Arch Linux (`strata-optmus-git`).

```bash
# Instalação no Arch Linux
cd packaging/arch
makepkg -si

# Início rápido
strata-optmus doctor --json
strata-optmus setup --write-config
strata-optmus launch --kernel xmad --model /path/to/model.gguf --dry-run
strata-optmus launch --kernel hfma2 --model /path/to/model.gguf --context 16384 --kv int8
strata-optmus status --json
strata-optmus stop
```

Documentação completa: [`docs/CLI-OPTMUS.md`](CLI-OPTMUS.md) e [`packaging/arch/README.md`](../packaging/arch/README.md).
