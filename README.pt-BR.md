# p100-strata-optmus-X

[![Read in English](https://img.shields.io/badge/lang-English-blue)](README.md)

Um fork **Tesla P100 (`sm_60`)** do [Strata](https://github.com/Niko1221/Strata) (rebaseado sobre `v0.2.41` / engine `0.1.93`), que reúne otimizações comunitárias para Pascal com padrões GP100 prontos para uso e reversão completa por chaves (switches).

> **Status: validado em hardware real de Tesla P100 PCIe 16 GB (2026-12-29).**

Em linguagem simples, este fork adapta a engine de inferência Strata para extrair mais desempenho da **NVIDIA Tesla P100 (`sm_60`, 16 GB HBM2)** — uma GPU Pascal que não tem Tensor Cores nem `dp4a`, apoiando-se em **FP16 / `HFMA2`** e aritmética inteira `XMAD`. O foco principal é rodar **Qwen4-35B-A3B GSQ-RCO (`IQ3_XXS` e `IQ2_S`, cache KV INT8/`Q4_0`)** em uma única **Tesla P100 PCIe 16 GB** (`Intel Xeon E5-1650 v3`, `X99-XD4`, `16 GB` de RAM do host, CUDA 12.8 `q4_lite`). As otimizações ligam automaticamente em placas GP100 e podem ser desativadas por chaves (switches).

- **Release atual:** [`v0.2.41-p100-optmus-1`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/releases/tag/v0.2.41-p100-optmus-1) (inclui partes sob MITNC-1.0 — veja [Créditos e licenças](#créditos-e-licenças))
- **Branch somente MIT:** [`p100-optmus-0235-mit`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0235-mit) (estado anterior do `main`, Strata `v0.2.35`, código somente MIT)

## Sumário

- [Strata oficial vs fork P100 (2027-01-01)](#strata-oficial-vs-fork-p100-2027-01-01) — Comparação direta de velocidade (`16K`–`256K`, com e sem MTP), gráficos e ressalvas
- [Benchmark comunitário: Tesla P100-SXM2 16 GB](#benchmark-comunitário-tesla-p100-sxm2-16-gb) — Teste independente em Qwen4 `IQ3_XXS` comparando build oficial e fork
- [Resultados consolidados da P100 e resistência de 1 hora](#resultados-consolidados-da-p100-e-resistência-de-1-hora) — Gráficos consolidados, recall em `106K`/`212K` e resistência agêntica
- [Guia de leitura do projeto](#guia-de-leitura-do-projeto) — Mapa por objetivo para compilar, consultar dados, entender kernels e contribuir
- [Créditos e licenças](#créditos-e-licenças) — Projetos upstream, limites MIT vs MITNC-1.0 e avisos legais

> **Nota:** **Multi-GPU não foi testado neste fork P100.** Todos os benchmarks do fork abaixo foram feitos em GPU única.

---

## Strata oficial vs fork P100 (2027-01-01)

Comparação **apenas de velocidade** entre o **Strata `v0.2.41` oficial** (sem alterações) e o **fork P100** na mesma GPU (nenhum resultado de acerto, agulhas ou qualidade é publicado neste relatório).

**Condições:** Tesla P100 PCIe 16 GB · driver NVIDIA padrão `580.196.11` · limite de `250 W` · Qwen4-35B-A3B `IQ2_S` · `--kv int8` · contexto `256K` · `1.024` tokens gerados por rodada · temp. inicial `63–64 °C` · MTP `spec 4` (mediana de 3 rodadas intercaladas por braço) · sem MTP: 1 rodada por caso.

![Prefill com MTP: oficial vs fork](docs/official-vs-fork-2027-01-01/charts/pt-BR/prefill_mtp.png)

![Decode com MTP: oficial vs fork](docs/official-vs-fork-2027-01-01/charts/pt-BR/decode_mtp.png)

### Com MTP (mediana de 3 rodadas, tok/s)

| Contexto | Prefill oficial | Prefill fork | Ganho no prefill | Decode oficial | Decode fork | Ganho no decode |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 686,8 | 998,1 | +45,3% | 77,8 | 102,1 | +31,2% |
| 40K | 682,6 | 1.022,8 | +49,8% | 70,0 | 91,7 | +30,9% |
| 223K (85%) | 527,1 | 954,0 | +81,0% | 61,0 | 84,2 | +38,0% |
| 256K | 511,3 | 950,9 | +86,0% | 61,5 | 86,8 | +41,1% |

<details>
<summary><strong>Sem MTP (1 rodada, tok/s) e gráficos sem MTP</strong></summary>

| Contexto | Prefill oficial | Prefill fork | Ganho no prefill | Decode oficial | Decode fork | Ganho no decode |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 694,6 | 1.002,7 | +44,4% | 55,2 | 69,5 | +25,9% |
| 40K | 684,9 | 1.034,4 | +51,0% | 54,6 | 67,6 | +23,6% |
| 223K (85%) | 530,5 | 964,8 | +81,9% | 47,5 | 62,6 | +31,9% |
| 256K | 512,2 | 953,7 | +86,2% | 46,5 | 62,3 | +34,0% |

Gráficos sem MTP: [prefill PNG](docs/official-vs-fork-2027-01-01/charts/pt-BR/prefill_nomtp.png) ([SVG](docs/official-vs-fork-2027-01-01/charts/pt-BR/prefill_nomtp.svg)) · [decode PNG](docs/official-vs-fork-2027-01-01/charts/pt-BR/decode_nomtp.png) ([SVG](docs/official-vs-fork-2027-01-01/charts/pt-BR/decode_nomtp.svg)) · SVGs com MTP: [prefill SVG](docs/official-vs-fork-2027-01-01/charts/pt-BR/prefill_mtp.svg) · [decode SVG](docs/official-vs-fork-2027-01-01/charts/pt-BR/decode_mtp.svg)

</details>

**Ressalvas principais:**
- **Throttling térmico:** as rodadas de `223K` e `256K` bateram `80 °C` com throttling térmico nos dois binários; as de `40K` bateram `80 °C` com throttling só no oficial (com e sem MTP).
- **Limite de potência:** o limite de `250 W` foi atingido em 20 rodadas (16 oficial, 4 fork).
- **Experts via `mmap`:** todas as rodadas válidas usaram `experts via mmap`, porque o host tinha pouca RAM livre.
- **Refações e teste 16K anterior:** 8 rodadas iniciais sem MTP terminaram com `rc=2` (< 1 s) e foram refeitas uma vez (`nomtp2_r1` no CSV). Em relação ao teste antigo de 128 tokens (`115 tok/s` no fork), o número de tokens gerados (`128` → `1.024`), a aceitação do MTP (`0,838` → `0,623`) e a temperatura inicial (`63` → `64 °C`) mudaram juntos, então a causa não foi verificada.

Relatório completo e dados: [`REPORT.pt-BR.md`](docs/official-vs-fork-2027-01-01/REPORT.pt-BR.md) · [`results-speed.csv`](docs/official-vs-fork-2027-01-01/results-speed.csv) · [Resumo anterior (128 tokens)](docs/OFFICIAL_VS_FORK_SUMMARY.pt-BR.md) · [Relatório anterior completo (128 tokens)](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md)

---

## Benchmark comunitário: Tesla P100-SXM2 16 GB

Relatado por **Gabriel (SoccerFire)** em `2027-01-01`: comparando o build oficial do Strata com o fork em **1× Tesla P100-SXM2-16GB** (power limit `300 W`, AMD Ryzen 5 4600G, `~46,4 GiB` de RAM, driver `580.196.11`, CUDA `13.0`, engine `0.1.93`) com **Qwen4-35B-A3B GSQ-RCO `IQ3_XXS`** (trunk view de 40 blocos).

Os valores são a **mediana das medianas das rodadas** (e intervalo mín–máx entre rodadas): o agregado oficial usa `1-oficial`, `4-oficial` e `5-oficial` (`1-oficial-validacao` permanece no repositório, fora do agregado); o agregado do fork usa `2-fork`, `3-fork` e `6-fork`.

| Métrica | Oficial (`1-oficial` + `4` + `5`) | Fork (`2` + `3` + `6`) | Fork / oficial |
| --- | ---: | ---: | ---: |
| Prompt short tok/s | 104,9 (103,2–106,6) | 126,1 (121,3–126,7) | **1,20x** |
| Decode short tok/s | 72,9 (72,7–73,2) | 93,2 (92,9–93,3) | **1,28x** |
| Prompt 4K tok/s | 669,0 (668,5–669,2) | 965,2 (960,7–965,8) | **1,44x** |
| Decode 4K tok/s | 66,6 (65,7–66,6) | 99,0 (98,1–99,4) | **1,49x** |
| Prompt 16K tok/s | 682,0 (681,9–682,2) | 1006,4 (1004,7–1007,6) | **1,48x** |
| Decode 16K tok/s | 67,4 (67,2–67,7) | 93,0 (92,6–95,7) | **1,38x** |

O TTFT melhorou entre 18% e 32% (`0,82x` short, `0,69x` 4K, `0,68x` 16K).

**Notas e ressalvas:**
- **Protocolo draft não padrão:** executou `strata bench run` com o perfil draft `strata-qwen38-thinking-v1-draft.1` (`thinking` ligado, `xhigh`) em um modelo Qwen4; os 9 requests de performance atingiram o teto de tokens ainda raciocinando.
- **Checagens de sanidade:** `10/12` em todas as 7 rodadas (`instruction 3/4`, `retrieval 3/4`, `tool call 4/4`); todas as falhas foram apenas formatação Markdown (fence de código ou negrito) com valor correto — nenhum valor errado.
- **Nota sobre os commits:** todos os arquivos `results.json` — **inclusive nas três rodadas do fork** — registram `strata_commit` `b931c30634583e5db46bb8ef95433b13d588c249`. O commit real do fork (`d4753b5`) foi informado pelo autor do teste e **não é verificado pelos arquivos entregues**.

Relatório completo e JSON/JSONL brutos: [`docs/bench-results/2027-01-01-community-p100-sxm2-qwen4-gsq-rco/README.pt-BR.md`](docs/bench-results/2027-01-01-community-p100-sxm2-qwen4-gsq-rco/README.pt-BR.md)

---

## Resultados consolidados da P100 e resistência de 1 hora

Estes marcos anteriores de validação foram medidos na **Tesla P100 PCIe 16 GB** (`Xeon E5-1650 v3`, `X99-XD4`, `16 GB` de RAM do host, CUDA 12.8 `q4_lite`) usando o módulo experimental de kernel Rust fora da árvore (`nvidia_rs`, informando `580.178.04`, build local `e04548fff` com patches SoftCeiling) com limite de **`210 W`** e teto térmico de **`80 °C`**. Nenhuma chave manual de kernel foi definida no `0.2.41`.

![Resumo Consolidado de Benchmarks e Resistência 1h — Tesla P100 (PT-BR)](docs/media/p100-optmus-0241-final-summary-ptbr.png)

<details>
<summary><strong>Resumo visual em linguagem simples (PT-BR)</strong></summary>

![Resumo para Leigos — Tesla P100 (PT-BR)](docs/media/p100-optmus-0241-resumo-leigos-ptbr.png)

</details>

| Marco validado (padrões `0.2.41`) | Prefill (tok/s) | Decode (tok/s) | VRAM de pico | Resultado / ressalva |
| --- | ---: | ---: | ---: | --- |
| **16K `IQ3_XXS`** (`15.999` tok, `--kv int8 --spec 4`) | **932,85** (+40,2% vs upstr. `0.2.38`) | **110,83** (+36,9%) | 15.070 MiB | `10.240/10.240` experts · paridade greedy 128/128 vs fork `0.2.38` · 0 Xids |
| **16K `IQ2_S`** (`15.999` tok, mediana 3×, `--kv int8 --spec 4`) | **942,62** (+43,1% vs `0.2.38`) | **119,01** (+34,2%) | 14.232 MiB | `-694 MiB` VRAM, `-4 °C` pico, `-26,9 W` média · 10.240/10.240 experts |
| **106K *Frankenstein*** (`106.002` tok, `IQ2_S` + visão CPU, `--kv q4_0`) | **467,6** (+31,5% vs `0.2.38`) | **46,7** (+30,8%) | 13.524 MiB | **5/5 recall** (frase final exata) · `-820 MiB` VRAM · rodadas únicas (`55` vs `69 °C` início) |
| **212K / 256K `INT8`** (`211.848` tok, 81% ctx, `IQ2_S` + visão CPU) | **512,9** (413,1 s) | **61,9** | 14.170 MiB | **9/9 acerto literal exato** · `91,1 W` média · `2,58 GiB` RAM pinada, `12.921 MiB` swap pico, `18,3 GB` disco · 0 Xids |
| **Resistência agêntica 1 hora** (`IQ3_XXS`, `3.715 s` @ 1 Hz) | **404,7** média (`822,7` T1 frio) | **50,3** média (42,5–90,4) | 15.596 MiB med | **61,9 min · 78 turnos · 123.251 tok** · pico `122.763` tok em voo · `74,6%` MTP · `75 °C` med / `77 °C` máx (`544 MHz` SM controle térmico passivo) · **0 Xids** |

Uma matriz separada no **driver NVIDIA padrão (`580.196.11`, `250,00 W`, `IQ2_S`, `--kv int8`, `128` tokens novos, `n=1`, 2026-12-31)** mediu **16K `946,65` / `114,83`**, **40K `932,87` / `115,94`**, **223K `890,39` / `114,34`** e **256K `879,42` / `118,85` tok/s** de prefill / decode; não há explicação para a diferença em relação aos números anteriores no `nvidia_rs`.

Leia mais: [`docs/P100_RESULTS.pt-BR.md`](docs/P100_RESULTS.pt-BR.md) · [`docs/P100_BENCHMARKS.md`](docs/P100_BENCHMARKS.md) (inglês) · [`docs/P100_STOCK_DRIVER_2026-12-31.md`](docs/P100_STOCK_DRIVER_2026-12-31.md) (inglês) · [`docs/P100_STATUS.pt-BR.md`](docs/P100_STATUS.pt-BR.md)

---

## Guia de leitura do projeto

Use a tabela abaixo para ir direto ao documento que você precisa:

| O que você quer fazer | Documentos principais |
| --- | --- |
| **Começar e compilar** | [Sobre](docs/ABOUT.pt-BR.md) · [Status e banca](docs/P100_STATUS.pt-BR.md) · [Compilar para `sm_60`](docs/BUILDING.pt-BR.md) · [CLI nativa (`strata-optmus`)](docs/CLI_NATIVE.pt-BR.md) · [Pacote Arch Linux (EN)](packaging/arch/README.md) |
| **Benchmarks e dados** | [Oficial vs fork 2027-01-01](docs/official-vs-fork-2027-01-01/REPORT.pt-BR.md) · [Comunidade P100-SXM2](docs/bench-results/2027-01-01-community-p100-sxm2-qwen4-gsq-rco/README.pt-BR.md) · [Resultados medidos](docs/P100_RESULTS.pt-BR.md) · [Benchmarks detalhados (EN)](docs/P100_BENCHMARKS.md) · [Matriz driver padrão (EN)](docs/P100_STOCK_DRIVER_2026-12-31.md) |
| **Kernels e hardware** | [O que há dentro (`FEATURES`)](docs/FEATURES.pt-BR.md) · [Verificação DP4A `sm_60`](docs/research/p100-dp4a-verificacao.md) · [Verificação router `256×8`](docs/research/p100-router-verificacao.md) · [Multi-GPU (upstream, **não testado neste fork P100**, EN)](docs/MULTI_GPU.md) |
| **Releases e licenças** | [`v0.2.41-p100-optmus-1`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/releases/tag/v0.2.41-p100-optmus-1) · [Branch `p100-optmus-0235-mit`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0235-mit) · [`LICENSE`](LICENSE) · [`P100-STRATA-SPECIAL-KERNELS.txt`](notices/P100-STRATA-SPECIAL-KERNELS.txt) |
| **Regras para agentes e contribuição** | [`AGENTS.pt-BR.md`](AGENTS.pt-BR.md) (conferência `rea` e restrições MITNC-1.0) · [`CLAUDE.md`](CLAUDE.md) (EN) · [Contribuição (EN)](.github/CONTRIBUTING.md) · [Roadmap](docs/ROADMAP.pt-BR.md) |

<details>
<summary><strong>Mais guias, relatórios anteriores, referências do upstream e avisos de licença</strong></summary>

- **CLI e roadmap:** [Referência completa da CLI (`CLI-OPTMUS.md`, inglês)](docs/CLI-OPTMUS.md) · [Roadmap](docs/ROADMAP.pt-BR.md)
- **Comparações anteriores (128 tokens):** [Resumo oficial vs fork](docs/OFFICIAL_VS_FORK_SUMMARY.pt-BR.md) · [Relatório completo oficial vs fork (hashes SHA-256 e DMA)](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md)
- **Guias do upstream e comunidade:** [README do Strata upstream](docs/lang/README.pt-BR.md) · [Índice de guias do upstream (EN)](docs/README.md) · [GPUs mais antigas (experimental, EN)](docs/OLDER_GPUS.md) · [Guia de benchmarks da comunidade (EN)](docs/COMMUNITY_BENCHMARKS.md) · [Índice de benchmarks da comunidade (EN)](docs/bench-results/COMMUNITY.md)
- **Regras completas (inglês):** [`AGENTS.md`](AGENTS.md)
- **Avisos de licença de terceiros:** [`notices/QR0N-P100-STRATA.txt`](notices/QR0N-P100-STRATA.txt) · [`notices/QWEN4-35B-A3B-APACHE-2.0.txt`](notices/QWEN4-35B-A3B-APACHE-2.0.txt) · [`notices/DFLASH2-TJM8874-MIT.txt`](notices/DFLASH2-TJM8874-MIT.txt) · [`notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt`](notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt)

</details>

---

## Créditos e licenças

O [Strata](https://github.com/Niko1221/Strata) upstream e o [qr0n/p100-strata](https://github.com/qr0n/p100-strata) são softwares de código aberto sob a Licença MIT. O material portado de [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels) não está uniformemente sob uma única licença: partes retiradas até o commit upstream `eb3d2e474` (antes de `86d5528`) permanecem sob a Licença MIT, enquanto partes retiradas a partir do commit `511a175` em diante (após a mudança de licença upstream em `86d5528`) seguem a Licença MIT + NO CLAUDE (MITNC-1.0). MITNC-1.0 não é classificada como código aberto segundo a definição da Open Source Initiative. Ambos os textos de licença estão preservados em `notices/P100-STRATA-SPECIAL-KERNELS.txt`.

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — engine de inferência upstream (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — kernels Pascal `sm_60`, NVFP4 e código NemoChonk P100 (MIT para portas de `eb3d2e474`; MITNC-1.0 para portas a partir de `511a175` / `86d5528` — consulte `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — backend `HFMA2` para gate/up na P100 (MIT — consulte `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — otimizações adicionais de prefill `sm_60`, Q8, HC e MTP

Todos os avisos originais de copyright e licença são preservados.

> Nota: Este é um fork independente e não é afiliado nem endossado pelo Strata upstream.
