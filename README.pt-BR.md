# p100-strata-optmus-X

[![Read in English](https://img.shields.io/badge/lang-English-blue)](README.md)

Um fork **opcional (opt-in)** para **Tesla P100 (`sm_60`)** do [Strata](https://github.com/Niko1221/Strata) (baseado em `v0.2.35`), que reúne otimizações comunitárias para Pascal em uma base de código limpa e controlada por chaves (switches).

> **Status: a branch `v0.2.41` foi validada em hardware real de Tesla P100 (2026-12-29); esta branch `main` (`v0.2.35`) não foi.**

**Documentação por assunto:**

[![Status](https://img.shields.io/badge/Status-banca_de_testes-blue)](docs/P100_STATUS.pt-BR.md) [![Novo benchmark](https://img.shields.io/badge/Novo_benchmark-2027--01--01-orange)](docs/official-vs-fork-2027-01-01/REPORT.pt-BR.md) [![Comparação anterior](https://img.shields.io/badge/Compara%C3%A7%C3%A3o_anterior-oficial_vs_fork-green)](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md) [![Resumo](https://img.shields.io/badge/Resumo-oficial_vs_fork-green)](docs/OFFICIAL_VS_FORK_SUMMARY.pt-BR.md) [![Sobre](https://img.shields.io/badge/Sobre-o_projeto-lightgrey)](docs/ABOUT.pt-BR.md) [![Resultados](https://img.shields.io/badge/Ultimos_resultados-P100-blue)](docs/P100_RESULTS.pt-BR.md) [![Recursos](https://img.shields.io/badge/Recursos-Pascal-blue)](docs/FEATURES.pt-BR.md) [![Compilação](https://img.shields.io/badge/Compila%C3%A7%C3%A3o-sm__60-blue)](docs/BUILDING.pt-BR.md) [![CLI](https://img.shields.io/badge/CLI_nativa-strata--optmus-blue)](docs/CLI_NATIVE.pt-BR.md) [![Roadmap](https://img.shields.io/badge/Roadmap-lightgrey)](docs/ROADMAP.pt-BR.md) [![Créditos e licenças](https://img.shields.io/badge/Cr%C3%A9ditos_e_licen%C3%A7as-lightgrey)](#créditos-e-licenças)

---

## Créditos e licenças

Este repositório se apoia em trabalho de código aberto licenciado sob MIT:

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — engine de inferência upstream (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — kernels Pascal `sm_60`, NVFP4 e código NemoChonk P100 (MIT em `main` até `eb3d2e474`; `p100-optmus-0241-special-mitnc` também inclui código MITNC-1.0 a partir de `511a175` — consulte `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — backend `HFMA2` para gate/up na P100 (MIT — consulte `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — otimizações adicionais de prefill `sm_60`, Q8, HC e MTP

> Nota de licença: esta branch `main` (`v0.2.35`) contém apenas as portas MIT (até `eb3d2e474`). A branch `p100-optmus-0241-special-mitnc`, que produziu estes resultados, também inclui código MIT + NO CLAUDE (`MITNC-1.0`) (a partir de `511a175`), que não é código aberto reconhecido pela OSI; consulte `notices/P100-STRATA-SPECIAL-KERNELS.txt` dessa branch.

Todos os avisos originais de copyright e licença são preservados.

> Nota: Este é um fork independente e não é afiliado nem endossado pelo Strata upstream.
