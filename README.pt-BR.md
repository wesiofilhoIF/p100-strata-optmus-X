# p100-strata-optmus-X

[![Read in English](https://img.shields.io/badge/lang-English-blue)](README.md)

Um fork **Tesla P100 (`sm_60`)** do [Strata](https://github.com/Niko1221/Strata) (rebaseado sobre `v0.2.41` / engine `0.1.93`), que reúne otimizações comunitárias para Pascal com padrões GP100 prontos para uso e reversão completa por chaves (switches).

> **Status: validado em hardware real de Tesla P100 PCIe 16 GB (2026-12-29).**

O estado anterior do `main` (Strata v0.2.35, código somente MIT) está preservado no branch [`p100-optmus-0235-mit`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0235-mit).

**Documentação por assunto:**

[![Status](https://img.shields.io/badge/Status-banca_de_testes-blue)](docs/P100_STATUS.pt-BR.md) [![Novo benchmark](https://img.shields.io/badge/Novo_benchmark-2027--01--01-orange)](docs/official-vs-fork-2027-01-01/REPORT.pt-BR.md) [![Comparação anterior](https://img.shields.io/badge/Compara%C3%A7%C3%A3o_anterior-oficial_vs_fork-green)](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md) [![Resumo](https://img.shields.io/badge/Resumo-oficial_vs_fork-green)](docs/OFFICIAL_VS_FORK_SUMMARY.pt-BR.md) [![Sobre](https://img.shields.io/badge/Sobre-o_projeto-lightgrey)](docs/ABOUT.pt-BR.md) [![Resultados](https://img.shields.io/badge/Resultados_medidos-P100-blue)](docs/P100_RESULTS.pt-BR.md) [![Recursos](https://img.shields.io/badge/Recursos-Pascal-blue)](docs/FEATURES.pt-BR.md) [![Compilação](https://img.shields.io/badge/Compila%C3%A7%C3%A3o-sm__60-blue)](docs/BUILDING.pt-BR.md) [![CLI](https://img.shields.io/badge/CLI_nativa-strata--optmus-blue)](docs/CLI_NATIVE.pt-BR.md) [![Roadmap](https://img.shields.io/badge/Roadmap-lightgrey)](docs/ROADMAP.pt-BR.md) [![Créditos e licenças](https://img.shields.io/badge/Cr%C3%A9ditos_e_licen%C3%A7as-lightgrey)](#créditos-e-licenças)

---

## Créditos e licenças

O [Strata](https://github.com/Niko1221/Strata) upstream e o [qr0n/p100-strata](https://github.com/qr0n/p100-strata) são softwares de código aberto sob a Licença MIT. O material portado de [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels) não está uniformemente sob uma única licença: partes retiradas até o commit upstream `eb3d2e474` (antes de `86d5528`) permanecem sob a Licença MIT, enquanto partes retiradas a partir do commit `511a175` em diante (após a mudança de licença upstream em `86d5528`) seguem a Licença MIT + NO CLAUDE (MITNC-1.0). MITNC-1.0 não é classificada como código aberto segundo a definição da Open Source Initiative. Ambos os textos de licença estão preservados em `notices/P100-STRATA-SPECIAL-KERNELS.txt`.

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — engine de inferência upstream (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — kernels Pascal `sm_60`, NVFP4 e código NemoChonk P100 (MIT para portas de `eb3d2e474`; MITNC-1.0 para portas a partir de `511a175` / `86d5528` — consulte `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — backend `HFMA2` para gate/up na P100 (MIT — consulte `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — otimizações adicionais de prefill `sm_60`, Q8, HC e MTP

Todos os avisos originais de copyright e licença são preservados.

> Nota: Este é um fork independente e não é afiliado nem endossado pelo Strata upstream.
