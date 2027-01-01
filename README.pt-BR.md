# p100-strata-optmus-X

[![Read in English](https://img.shields.io/badge/lang-English-blue)](README.md)

Um fork **Tesla P100 (`sm_60`)** do [Strata](https://github.com/Niko1221/Strata) (rebaseado sobre `v0.2.41` / engine `0.1.93`), que reúne otimizações comunitárias para Pascal com padrões GP100 prontos para uso e reversão completa por chaves (switches).

> **Status: validado em hardware real de Tesla P100 PCIe 16 GB (2026-12-29).**
> Compilado com CUDA 12.8 (`sm_60`, `q4_lite`) em uma **Tesla P100 PCIe 16 GB** física, `Intel Xeon E5-1650 v3`, placa-mãe `X99-XD4` e `16 GB` de RAM do host. Os resultados dos itens abaixo foram medidos no módulo experimental de kernel Rust fora da árvore `NVDriver` (`nvidia_rs`, informando `580.178.04`; build local `e04548fff` com patches GP100 SoftCeiling ainda não publicados) com userspace NVIDIA `580.196.11`, limite de potência de `210 W` e SoftCeiling de `80 °C`. Um conjunto posterior, medido em 2026-12-31 com o módulo de kernel padrão NVIDIA `580.196.11` a `250.00 W`, é publicado separadamente: **16K `946.65` / `114.83`, 40K `932.87` / `115.94`, 223K `890.39` / `114.34`, 256K tokens `879.42` / `118.85` tok/s de prefill / decode**. Não há explicação para a diferença em relação aos números anteriores. Detalhes: [docs/P100_STOCK_DRIVER_2026-12-31.md](docs/P100_STOCK_DRIVER_2026-12-31.md). Nenhuma chave manual de kernel foi definida no `0.2.41`. Todos os números são de rodadas únicas, exceto 16K `IQ2_S`, que é a mediana de 3 rodadas alternadas sem limitação térmica; todos os ganhos em `%` comparam configurações estritamente iguais em quantização, maçã com maçã:
> - **16K (`15,999` tok, `IQ3_XXS`, `--kv int8 --spec 4`):** **932.85 tok/s de prefill (+40.2%) / 110.83 tok/s de decode (+36.9%)** contra o upstream `0.2.38` sem limitação térmica (`10,240/10,240` experts residentes; paridade greedy 128/128 contra o fork `0.2.38`; prefixo comum de 53/128 contra o upstream `0.2.38`, em que as rodadas MTP de 47 → 41 contribuem para o ganho de +36.9% no decode, ~+19% por rodada).
> - **16K (`15,999` tok, `IQ2_S`, `--kv int8 --spec 4`, mediana de 3× alternadas sem limitação térmica):** **942.62 tok/s de prefill (+43.1%) / 119.01 tok/s de decode (+34.2%)** (`-694 MiB` de VRAM, `-4 °C` de pico, `-26.9 W` de média / `-42.2 W` de pico de potência contra o `0.2.38 IQ2_S` sem limitação térmica, `10,240/10,240` experts residentes; uma rodada do `0.2.38` caiu para `1303 MHz` — `13 MHz` abaixo do corte de `1316 MHz` do script — e foi incluída; sem ela o resultado seria `+42.8% / +34.9%`).
> - **Contexto longo 128K e 256K (`IQ2_S` + visão na CPU, `--spec 4`):** **467.6 tok/s de prefill (+31.5%) / 46.7 tok/s de decode (+30.8%)** em **106,002 tokens** (*Frankenstein* 1-shot, `--kv q4_0`, `-820 MiB` de VRAM contra `0.2.38 IQ2_S`; `5/5` de acerto nas duas versões — 4 respostas factuais + frase final exata; rodadas únicas, sem pareamento de temperatura: `0.2.38` começou a `55 °C`, `0.2.41` a `69 °C`), **52.5 tok/s** em **118,884 tokens** no OpenCode multi-turno, e **512.9 tok/s de prefill / 61.9 tok/s de decode** em **211,848 tokens (81% de 256K, `--kv int8 --kv-resident 65536`; o prompt repete *Frankenstein* duas vezes + 3 blocos de agulha plantados)** com **9/9 de acerto exato** (`14,170 MiB` de VRAM, `91.1 W` de média, `0` Xids; custo no host de `16 GB` de RAM: `2.58 GiB` de RAM pinada para o cache KV INT8, `12,921 MiB` de pico de swap com `12,276 MiB` usados no início, `18.3 GB` de leitura de disco).
> - **Resistência contínua de 1 hora com agente ativo (`IQ3_XXS`, `3,715 s` @ telemetria `1 Hz`):** **78 turnos reais no OpenCode**, **123,251 tokens gerados** a **50.3 tok/s** de média ponderada (`42.5–90.4 tok/s`), pico de **122,763 tokens em voo (93.7% de 128K)**, `92.4%` de reuso de prefixo KV (`4.99M` tokens), `74.6%` de aceite MTP, `75 °C` de mediana / `77 °C` de máxima, `86.2 W` de média (`202.8 W` de pico), clock do SM mantido em `544 MHz` de mediana pelo controle térmico passivo do driver (começa em `~72 °C`, limite de `80 °C`; HBM2 permaneceu em `715 MHz`), VRAM estável, e **`0` Xids da NVIDIA**.

---

## Strata oficial vs fork P100

Comparação de velocidade entre o **Strata oficial** (tag `v0.2.41`, commit `b931c30`, sem alterações) e o **fork P100** (build `bench-0241-404`, otimizações para Pascal `sm_60`), rodando o mesmo modelo Qwen4 `IQ2_S` (`--kv int8`, MTP spec 4) na mesma Tesla P100 16 GB com o driver NVIDIA padrão `580.196.11` a `250 W`. Velocidade em tok/s (mediana das rodadas, maior é melhor):

![Prefill: oficial × fork](docs/official-vs-fork/prefill_pt.svg)

![Decode: oficial × fork](docs/official-vs-fork/decode_pt.svg)

| Cenário | Prefill oficial | Prefill fork | Ganho | Decode oficial | Decode fork | Ganho |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 662 | 940 | +42% | 88 | 115 | +31% |
| 40K | 657 | 962 | +46% | 94 | 118 | +26% |
| 223K (85%) | 504 | 888 | +76% | 80 | 114 | +43% |
| 256K | 487 | 869 | +78% | 87 | 106 | +22% |

Comparação completa, condições do teste, hashes das saídas e ressalvas: [docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md) · dados brutos de cada rodada: [docs/official-vs-fork/results.csv](docs/official-vs-fork/results.csv).

---

## Sobre este projeto

O objetivo principal é rodar em velocidade máxima **Qwen4 35B A3B GSQ-RCO (`IQ3_XXS` e `IQ2_S`, cache KV INT8/Q4_0)** em uma **Tesla P100 PCIe 16 GB** combinada com um host de `16 GB` de RAM.

Pascal (`sm_60`) não tem Tensor Cores nem `dp4a`, então os caminhos rápidos usuais de GPU não se aplicam — em vez disso, ele se destaca com **FP16 / `HFMA2`** e matemática inteira baseada em `XMAD`. Este fork reúne os melhores kernels `sm_60` e melhorias de compactação de VRAM disponíveis publicamente em uma única base de código, ativados automaticamente em placas Pascal GP100 (`sm_60`) via `nv_defaults.cpp` e ainda controláveis por chaves (`STRATA_SM60_PERF=0` desativa a tabela principal de desempenho GP100 mantendo as 2 chaves NVFP4; `STRATA_DEFAULTS=026` mantém 7 chaves básicas + 2 NVFP4; qualquer chave individual pode ser substituída com `=0`).

### Feito com colaboração de IA

Este trabalho de fusão e integração foi realizado com **Claude**, **ChatGPT**, **OpenCode** e **Antigravity** — portando patches entre versões do upstream, resolvendo conflitos, auditando diffs, corrigindo problemas de teste e portabilidade e validando benchmarks em hardware físico de Tesla P100.

#### Modelos de IA usados

Nenhum modelo fez este trabalho sozinho. Além do mantenedor humano, estes modelos executaram tarefas neste fork e nos testes na P100 (implementação, revisão, debate, benchmarks, documentação):

| Empresa | Modelos | Trabalho principal |
|---|---|---|
| Anthropic | Claude Opus 5.5, Opus 5.6, Sonnet 5.6, Sonnet 5.5, Haiku 5.5 | coordenação, revisão de código, benchmarks, gráficos, documentação |
| OpenAI (Codex) | GPT-6.3 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna | revisões independentes, avaliação de kernels/soak, depuração CUDA, ferramentas do host |
| Google (Antigravity) | Gemini 4 Neon, Gemini 4 Hydrogen, Gemini Helium | implementação, tarefas do driver GP100, revisão, benchmarks, debate |
| xAI | Grok 4.7 | compatibilidade P100/V100, revisão do driver, testes |
| Cursor | Composer 2.5 | etapas de port, correções de revisão, debate |
| Tencent | Hy4, Hy4 Flash, Hy4.1 Flash | port 0.2.41, builds, A/B, relatórios e publicação |
| Alibaba (Qwen) | Qwen4-Max; Qwen4 35B A3B local (também via OpenRouter) | especificações, revisão, debate; testes agênticos servidos por este fork |
| DeepSeek | DeepSeek V4.1 Flash, V4 Pro | notices, documentação, auditorias, ports |
| Xiaomi | MiMo V2.6 Pro | correção GP100 DP4A / Q8 |
| Zhipu | GLM-5.3, GLM-5.4 | testes/notices, análise do upstream |

Os papéis são um resumo tirado do histórico de tarefas, não uma medida de quanto cada modelo contribuiu.

---

## Resultados medidos (Tesla P100 PCIe 16 GB)

![Tesla P100 Consolidated Benchmark & 1-Hour Endurance Summary](docs/media/p100-optmus-0241-final-summary.png)

![Resumo Consolidado de Benchmarks e Resistência 1h — Tesla P100 (PT-BR)](docs/media/p100-optmus-0241-final-summary-ptbr.png)

<details open>
<summary><strong>Resumos para Leigos / Plain-Language Summaries (PT-BR & EN)</strong></summary>

![Resumo para Leigos — Tesla P100 (PT-BR)](docs/media/p100-optmus-0241-resumo-leigos-ptbr.png)

![Plain-Language Summary — Tesla P100 (EN)](docs/media/p100-optmus-0241-final-summary-simple.png)

</details>

Detalhamento completo, ressalvas térmicas, gráfico detalhado de 4 painéis ([docs/media/p100-optmus-0241-benchmarks.png](docs/media/p100-optmus-0241-benchmarks.png)), SVG de auditoria agêntica de 5 turnos ([docs/media/p100-iq3xxs-0241-agentic.svg](docs/media/p100-iq3xxs-0241-agentic.svg)) e CSVs brutos: [docs/P100_BENCHMARKS.md](docs/P100_BENCHMARKS.md) · [p100-optmus-0241-benchmarks.csv](docs/data/p100-optmus-0241-benchmarks.csv) · [p100-iq3xxs-0241-1h-agentic-turns.csv](docs/data/p100-iq3xxs-0241-1h-agentic-turns.csv) · [p100-iq3xxs-0241-1h-telemetry-1hz.csv](docs/data/p100-iq3xxs-0241-1h-telemetry-1hz.csv). Todas as diferenças em porcentagem comparam estritamente **configurações iguais em quantização, maçã com maçã**.

### Contexto curto e médio (`--kv int8 --spec 4 --greedy --max-new 128`)

| Build / Prompt / Quant | Temp. início → pico | Prefill (tok/s) | Decode (tok/s) | ms/rodada (MTP) | Espera de anel | Experts residentes | Potência / Clk SM | VRAM de pico |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2K (`1,999` tok) — Upstream `0.2.38` · `IQ3_XXS`** | 42 → 52 °C | 581.11 | 71.47 | 32.0 (3.71) | 23.421 ms | 10,226 / 10,240 | 193.0 W pk / 1328 MHz | 15,630 MiB |
| **2K (`1,999` tok) — Fork `0.2.38` · `IQ3_XXS`** | 64 → 72 °C | 601.16 | 65.52 | 31.5 (3.63) | 23.024 ms | 10,223 / 10,240 | 205.2 W pk / 1328 MHz | 15,630 MiB |
| **2K (`1,999` tok) — Fork `0.2.41` · `IQ3_XXS`** | 57 → 64 °C | **650.85** (+12.0% vs upstr. / +8.3% vs fork) | **81.03** (+13.4% vs upstr. / +23.7% vs fork) | **24.7** (2.50) | **0.000 ms** | **10,240 / 10,240** | **171.5 W pk / 1328 MHz** | **15,068 MiB** |
| **16K (`15,999` tok) — Upstream `0.2.38` · `IQ3_XXS`** | 56 → 71 °C | 665.57 | 80.97 | 33.6 (4.25) | 24.479 ms | 10,226 / 10,240 | 228.4 W pk / 1328 MHz | 15,634 MiB |
| **16K (`15,999` tok) — Fork `0.2.38` · `IQ3_XXS` (limitado)** | 65 → 74 °C | 506.61 | 59.50 | 52.5 (6.99) | 39.199 ms | 10,223 / 10,240 | 220.9 W pk / 797..1328 MHz | 15,602 MiB |
| **16K (`15,999` tok) — Pure Strata v12 + 42 envs · `IQ3_XXS`** | 64 → 72 °C | 776.35 | 88.88 | 32.0 (2.99) | 0.000 ms | 10,240 / 10,240 | 207.5 W pk / 974..1328 MHz | 15,046 MiB |
| **16K (`15,999` tok) — Fork `0.2.41` · `IQ3_XXS`** | 59 → 72 °C | **932.85** (+40.2% vs upstr.) | **110.83** (+36.9% vs upstr.) | **28.2** (3.11) | **0.000 ms** | **10,240 / 10,240** | **209.0 W pk / 1328 MHz** | **15,070 MiB** |
| **16K (`15,999` tok) — Fork `0.2.38` · `IQ2_S` (mediana 3×)** | 50 → 69 °C | 658.94 | 88.65 | 30.3 (3.94) | 0.000 ms | 10,240 / 10,240 | 128.9 W avg (236.2 W pk) / 1303..1328 MHz | 14,926 MiB |
| **16K (`15,999` tok) — Fork `0.2.41` · `IQ2_S` (mediana 3×)** | 52 → 65 °C | **942.62** (+43.1%) | **119.01** (+34.2%) | **25.6** (2.71) | **0.000 ms** | **10,240 / 10,240** | **102.0 W avg (193.9 W pk) / 1316..1328 MHz** | **14,232 MiB** |

### Contexto longo 128K e 256K (`--spec 4`, `--kv q4_0` / `--kv int8`)

| Build / Carga | Tokens do prompt | Prefill (tok/s) | Decode (tok/s) | Experts residentes | VRAM de pico | Temp. início → pico / Potência média (pico) | Acurácia / Notas |
|---|---:|---:|---:|---:|---:|---:|---|
| **Fork `0.2.41` · `IQ3_XXS`** (85% de 128K 1-shot) | 111,410 | **464.98** (239.6 s pf) | **36.23** | **10,240 / 10,240** | 15,600 MiB (15.2 GiB) | 65 → 76 °C / 93.1 W (185.4 W pk) | MTP 55.1% · coerente · 0 Xids |
| **Fork `0.2.38` · `IQ2_S` + Visão CPU** (*Frankenstein* 1-shot) | **106,002** | 355.7 | 35.7 | 10,240 / 10,240 | 14,344 MiB (14.0 GiB) | 55 → 78 °C / 109.7 W (243.0 W pk) | **5/5 recall (frase final exata)** · MTP 62.5% · 0 Xids |
| **Fork `0.2.41` · `IQ2_S` + Visão CPU** (*Frankenstein* 1-shot) | **106,002** | **467.6** (+31.5%) | **46.7** (+30.8%) | **10,240 / 10,240** | **13,524 MiB (13.2 GiB, -820 MiB)** | 69 → 76 °C / 91.1 W (129.2 W pk) | **5/5 recall (frase final exata)** · MTP 57.9% · 0 Xids |
| **Fork `0.2.41` · `IQ2_S` + Visão CPU** (OpenCode 90.7% ctx) | **118,884** | **398.0** (incr.) | **52.5** | **10,240 / 10,240** | — | — | 97.5% acerto KV em VRAM · 2,545 tok · 0 Xids |
| **Fork `0.2.41` · `IQ2_S` + Visão CPU** (256K `INT8` 1-shot) | **211,848** (81% 256K) | **512.9** (413.1 s) | **61.9** | **10,240 / 10,240** | **14,170 MiB (13.8 GiB)** | 65 → 76 °C / **91.1 W** (135.1 W pk) | **9/9 exato e literal** · MTP 70.5% · 95.9% acerto KV · 0 Xids |
| **Driver padrão `580.196.11`, `250 W`** (16K / 256K, `IQ2_S`, int8) | **15,999** | **946.65** | **114.83** | **10,240 / 10,240** | **15,035 MiB** | 59 → 71 °C / 246.2 W pk | n=1 · sem explicação versus linhas anteriores |
| **Driver padrão `580.196.11`, `250 W`** (40K / 256K, `IQ2_S`, int8) | **39,999** | **932.87** | **115.94** | **10,240 / 10,240** | **15,035 MiB** | 57 → 76 °C / 230.7 W pk | n=1 · sem explicação versus linhas anteriores |
| **Driver padrão `580.196.11`, `250 W`** (223K / 256K, `IQ2_S`, int8) | **222,821** | **890.39** | **114.34** | **10,240 / 10,240** | **15,047 MiB** | 58 → 80 °C / 236.2 W pk | n=1 · sem explicação versus linhas anteriores |
| **Driver padrão `580.196.11`, `250 W`** (256K tokens, `IQ2_S`, int8) | **255,999** | **879.42** | **118.85** | **10,240 / 10,240** | **15,047 MiB** | 59 → 80 °C / 237.1 W pk | n=1 · prompt é o texto de 111K repetido · sem explicação versus linhas anteriores |
| **Fork `0.2.41` · `IQ3_XXS`** (auditoria OpenCode `a3f0c0952`) | **27.6K → 52.3K** | **812.6** (T1 frio) | **86.9 → 51.4** | **10,240 / 10,240** | 15,520 MiB total da placa (556 MiB livre p/ eng.) | 71–75 °C | 5 turnos · 15,459 tok · MTP 74.5% · 98.3%–99.8% acerto KV · [SVG](docs/media/p100-iq3xxs-0241-agentic.svg) |
| **Fork `0.2.41` · `IQ3_XXS`** (resistência 1h @ 1 Hz) | **26.8K → 116.5K** (122.8K em voo) | **404.7** média (**822.7** T1 frio) | **50.3** média (42.5–90.4) | **10,240 / 10,240** | 15,596 MiB med (15,854 MiB pk) | 56 → 77 °C (75 °C med) / 86.2 W (202.8 W pk) | 61.9 min · 78 turnos · 123,251 tok · MTP 74.6% · 97.7%–99.7% acerto KV · 0 Xids |

- **Paridade greedy (`0.2.41` padrão vs `0.2.38`):** paridade greedy 128/128 contra o fork 0.2.38 (`41` rodadas, `3.15 tok/rodada`); prefixo comum de 53/128 contra o upstream 0.2.38 (as rodadas MTP de 47 → 41 contribuem para o ganho de +36.9% no decode, ~+19% por rodada) em 16K `IQ3_XXS`, e prefixo comum de `74/128` em 2K `IQ3_XXS` e 16K `IQ2_S` contra o fork `0.2.38`, com `0` Xids da NVIDIA.
- **Nota sobre a mediana 3× em 16K `IQ2_S`:** uma rodada do `0.2.38` caiu para `1303 MHz` (`13 MHz` abaixo do corte de `1316 MHz` do script) e foi incluída; sem ela o resultado seria `+42.8% / +34.9%`.
- **Ressalva do *Frankenstein* 106K:** rodadas únicas, sem pareamento de temperatura: `0.2.38` começou a `55 °C`, `0.2.41` a `69 °C`; `-820 MiB` de VRAM contra `0.2.38 IQ2_S`; `5/5` de acerto nas duas versões (4 respostas factuais + frase final exata).
- **Prompt e custo no host do 256K `INT8` (sistema com `16 GB` de RAM):** o prompt repete *Frankenstein* duas vezes + 3 blocos de agulha plantados (`211,848` tokens, `81%` de 256K); `2.58 GiB` de RAM pinada para o cache KV INT8, `12,921 MiB` de pico de swap (`12,276 MiB` já usados no início) e `18.3 GB` de leitura de disco durante a requisição.
- **Controle térmico na resistência de 1 hora:** clock do SM mantido em `544 MHz` de mediana pelo controle térmico passivo do driver (começa em `~72 °C`, limite de `80 °C`; HBM2 permaneceu em `715 MHz`).
- **Validação de serviço 128K (`--max-context 131072 --kv q4_0 --kv-resident 32768 --mtp ... --spec 4`):** `10,240 / 10,240` experts residentes (`15,392 MiB` ocioso / `15,600 MiB` de pico em `IQ3_XXS`; `13,524 MiB` de pico em `IQ2_S` + visão na CPU), caminho de acerto no dispositivo sem doorbell ativo, CUDA graphs de verificação capturados sem erros para `T=1..6, 12`, `0` Xids da NVIDIA.
- **Correções principais que viabilizaram estes números prontos para uso:**
  1. `STRATA_NATIVE_DENSE_ARENA=1` + `STRATA_ROPE_TABLE_SKIP=1` (-5 a -32 MiB) reduziram ~532–562 MiB de overhead de VRAM em `IQ3_XXS` (2K–16K) e ~694–820 MiB em `IQ2_S` (16K–106K), sobretudo ao eliminar fragmentação de slabs CUDA por matriz, acomodando todos os `10,240 / 10,240` experts roteados na VRAM e removendo esperas de anel de `39.2 ms/rodada` (`g_hc_scratch` mantém pares separados por classe — 8 MiB em `q4_lite` — para segurança em atendimento em lote concorrente e captura de CUDA graphs).
  2. Adicionado `kq_dense_sm60.cuh` (`STRATA_KQ_DENSE_SM60=1`, MITNC-1.0) integrado a `native_mmvq.cu` (compondo corretamente após `q8_packed_mmvq` e ignorando `native_mmvq_il_supported` para os tipos cobertos).
  3. Corrigidos `Gemm::bf16()` (caminho FP16 `pascal_hgemm` com scratch `mult=1`), `Gemm::f16_impl()` (`!took_moe`) e formatos `2048x512`/`512x2048` de `q4_lite` em `engine/src/prefill/gemm.cu`.
  4. Habilitada a pilha GP100 verificada por padrão em `nv_defaults.cpp` (`STRATA_IQ_SM60_IMPL=xmad`, `STRATA_KQ_EXPERT_SM60=1`, `STRATA_KQ_DENSE_SM60=1`, `STRATA_HGEMM_SM60=3`, `STRATA_PATTN_SM60=1`, `STRATA_SELECT_SIMT=3`, `STRATA_ATTN_SM60_HFMA2=1`, `STRATA_Q8_INPLACE_MIN_OUT=128`, `STRATA_GR_Q8_SM60=12`, `STRATA_MTP_HC_Q8=1`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_NATIVE_DENSE_ARENA=1`, `STRATA_ROPE_TABLE_SKIP=1` e as chaves rápidas de prefill).

---

## O que há dentro (vs. Strata upstream v0.2.41)

Na Tesla P100 (`sm_60`), a pilha verificada abaixo está **ativada por padrão** (`STRATA_SM60_PERF=0` ou `STRATA_DEFAULTS=026` desativa a tabela; cada chave individual pode ser substituída com `=0`):

- **Experts Pascal IQ2 / IQ3 e K-quant, além de GEMV denso**
  - `STRATA_IQ_SM60_IMPL=xmad` (ligada por padrão no GP100) com `STRATA_IQ_SM60_SMEM_GRID` e `STRATA_IQ_SM60_SMEM_SIGNS` opcionais (mantidas opcionais; A/B em 16K mostrou resultado neutro/mais lento sob carga térmica)
  - `STRATA_KQ_EXPERT_SM60=1` e `STRATA_KQ_DENSE_SM60=1` (`kq_dense_sm60.cuh`, XMAD de 16 bits em taxa máxima para Q4_K/Q5_K/Q6_K/Q4_0/IQ4_XS/IQ4_NL/Q8_0 denso + head)
  - Backend alternativo `HFMA2` para gate/up, de `qr0n/p100-strata`, para testes A/B
- **Otimizações de prefill**
  - Chaves `STRATA_P100_PREFILL_FAST` (ligadas por padrão no GP100; `=0` desativa)
  - `STRATA_PF_H2_SM60=1` (opcional) para executar experts de prompt roteados como blocos `half2`
  - `STRATA_HGEMM_SM60=3`: HGEMM denso nativo `HFMA2` + MoE split-K (formatos `q4_lite` + caminho FP16 `bf16`)
- **Compactação de VRAM e residência sem doorbell**
  - `STRATA_NATIVE_DENSE_ARENA=1`: único slab denso contíguo (elimina fragmentação de granulos CUDA de 2 MiB em 490 matrizes densas)
  - `STRATA_ROPE_TABLE_SKIP=1` (-5 a -32 MiB)
  - `STRATA_VERIFY_DEVICE_HITS=1`: planejamento de acertos no próprio dispositivo com todos os 10,240 experts residentes
- **Atenção e QSA**
  - `STRATA_ATTN_SM60_HFMA2=1` e `STRATA_PATTN_SM60=1` para decode e prefill com cache KV INT8
  - Block scorers `STRATA_SELECT_SIMT=3` / `STRATA_SCORES_DX_HFMA2=1` para seleção QSA
- **Q8_0 e Hyper-Connections (HC)**
  - `STRATA_Q8_INPLACE=1` + `STRATA_Q8_INPLACE_MIN_OUT=128` + `STRATA_Q8_SM60_EXACT=1` (120+ matrizes densas Q8_0 empacotadas in-place a +0 MiB de VRAM)
  - `STRATA_GR_Q8_SM60=12` — kernels `HFMA2` de HC com planos empacotados (+0 MiB de VRAM)
  - `STRATA_Q8_SM60_HFMA2` (opcional) — produtos de blocos em FP16 para GEMV Q8_0
- **Decodificação especulativa (MTP e DFlash2)**
  - `STRATA_MTP_HC_Q8=1`, `STRATA_MTP_PRIORITY=1`, `STRATA_MTP_FUSE_HEAD_GR=1`
  - `STRATA_MTP_PENALTY=1` (opcional) — rascunhos greedy com penalidade
  - Caminhos opcionais `HFMA2` / Q4 head para DFlash2
- **Extras de CPU (AVX2)**
  - Caminhos opcionais multi-token Q6 / Q8
  - `STRATA_NVFP4_AVX2_PACKED=1` para experts NVFP4 em CPU
- **Extras opcionais de `P100-Strata-Special-Kernels`**
  - **Kernels `sm_60` para NVFP4 (`type 40`)** via `STRATA_NVFP4_SM60=1` (voltados à geometria `flash_next`; não afetam Qwen4 `IQ3_XXS`)
  - **Alvo autônomo NemoChonk 95B (`strata-nemochonk-p100`)**, ligado por padrão em compilações CUDA nativas com `STRATA_EXPERIMENTAL_SM60=ON` e desligado caso contrário (`-DSTRATA_BUILD_NEMOCHONK_P100=ON/OFF` substitui); tem seu próprio binário/servidor via `--port`, não integrado ao launcher do Strata; `--dflash2 DIR` é compilado a partir de Special-Kernels 511a175 (MITNC-1.0; não testado em GPU neste fork).

---

## Compilando para `sm_60`

Requer **CUDA 12.8** (CUDA 13+ removeu o suporte a `sm_60`) e um compilador host compatível (por exemplo, `g++-14`).

Usando os presets CMake incluídos (`engine/CMakePresets.json`):

```bash
export PATH=/opt/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/opt/cuda-12.8/lib64

cd engine
cmake --preset p100-sm60
cmake --build --preset p100-sm60
ctest --preset p100-sm60
```

Para uma compilação CLI somente CPU (sem CUDA):

```bash
cd engine
cmake --preset p100-optmus-cpu
cmake --build --preset p100-optmus-cpu
ctest --preset p100-optmus-cpu
```

Flags explícitas equivalentes (se você quiser personalizar caminhos ou desativar NemoChonk):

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

Passe `-DSTRATA_BUILD_NEMOCHONK_P100=OFF` se quiser omitir o alvo autônomo `strata-nemochonk-p100` (ativado por padrão em compilações CUDA nativas com `STRATA_EXPERIMENTAL_SM60=ON`).

### Matriz de paridade P100 Day-1 e CI

- **`tools/p100_parity_matrix.py`**: executa a linha de base (todas as chaves experimentais removidas) contra cada chave opcional `sm_60` individualmente, verificando desvio de saída greedy, NaN/Inf e, opcionalmente, a diferença absoluta máxima de logits com `--dump-logits` (gera relatórios JSON e Markdown).
- **`.github/workflows/optmus-ci.yml`**: substitui os workflows herdados do upstream (que miravam runners do upstream/`sm_120`) por um workflow enxuto de CLI/testes/sintaxe em CPU mais um job manual de compilação CUDA 12.8 `sm_60`.

---

## CLI nativa (`strata-optmus`) e pacote Arch Linux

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

Documentação completa: [`docs/CLI-OPTMUS.md`](docs/CLI-OPTMUS.md) e [`packaging/arch/README.md`](packaging/arch/README.md).

---

## Roadmap

- [x] Portar e rebasear kernels comunitários `sm_60` sobre Strata `v0.2.41`
- [x] Compilar `q4_lite` / `sm_60` com CUDA 12.8 e executar testes de CPU (`nv_defaults_test`, `strata_optmus_cli_test` 202/202)
- [x] Integrar o alvo opcional NemoChonk P100 e os kernels NVFP4
- [x] Limpeza de testes/UBSan nos componentes de CPU: `ctest --preset p100-optmus-cpu-san` (ASan + UBSan, UBSan não recuperável; apenas caminhos de CPU, caminhos de GPU não cobertos) passa 262/262 (252 executados, 10 ignorados por falta de hardware como AVX-512)
- [x] Varredura de sanitização de snapshot dos arquivos rastreados em `HEAD` (strings com formato de token, chaves privadas, caminhos pessoais; histórico completo do git não verificado): limpo
- [x] Chegada do hardware (Tesla P100 PCIe 16 GB)
- [x] Validação ao vivo em GPU e paridade greedy 16K `IQ3_XXS` (`128/128` correspondência exata contra fork `0.2.38`, `0` Xids da NVIDIA)
- [x] Benchmarks reais (`IQ3_XXS` 16K: `932.85 / 110.83 tok/s`; `IQ2_S` 16K mediana 3×: `942.62 / 119.01 tok/s`; `IQ2_S` 106K *Frankenstein*: `467.6 / 46.7 tok/s`, `5/5` de acerto (frase final exata); `IQ2_S` 256K `INT8` (`211.8K` tok): `512.9 / 61.9 tok/s`, `9/9` exato; resistência agêntica de 61.9 min @ 1 Hz com `IQ3_XXS`: `78` turnos, `123,251` tok a `50.3 tok/s` de média, `0` Xids)
- [x] Matriz com driver padrão, 2026-12-31 (`580.196.11`, `250 W`, `IQ2_S` int8, n=1): 16K `946.65 / 114.83`, 40K `932.87 / 115.94`, 223K `890.39 / 114.34`, 256K tokens `879.42 / 118.85`. Não há explicação para a diferença em relação aos números anteriores. [docs/P100_STOCK_DRIVER_2026-12-31.md](docs/P100_STOCK_DRIVER_2026-12-31.md)
- [x] Aviso de licença MITNC-1.0 (`notices/P100-STRATA-SPECIAL-KERNELS.txt`) confirmado pelo proprietário para os kernels portados ativados por padrão (`kq_dense_sm60.cuh`), e `g_hc_scratch` restaurado para pares separados por classe em `engine/src/core/native_dense.cpp` para segurança em atendimento em lote concorrente e captura de graphs

---

## Créditos e licenças

O [Strata](https://github.com/Niko1221/Strata) upstream e o [qr0n/p100-strata](https://github.com/qr0n/p100-strata) são softwares de código aberto sob a Licença MIT. O material portado de [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels) não está uniformemente sob uma única licença: partes retiradas até o commit upstream `eb3d2e474` (antes de `86d5528`) permanecem sob a Licença MIT, enquanto partes retiradas a partir do commit `511a175` em diante (após a mudança de licença upstream em `86d5528`) seguem a Licença MIT + NO CLAUDE (MITNC-1.0). MITNC-1.0 não é classificada como código aberto segundo a definição da Open Source Initiative. Ambos os textos de licença estão preservados em `notices/P100-STRATA-SPECIAL-KERNELS.txt`.

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — engine de inferência upstream (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — kernels Pascal `sm_60`, NVFP4 e código NemoChonk P100 (MIT para portas de `eb3d2e474`; MITNC-1.0 para portas a partir de `511a175` / `86d5528` — consulte `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — backend `HFMA2` para gate/up na P100 (MIT — consulte `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — otimizações adicionais de prefill `sm_60`, Q8, HC e MTP

Todos os avisos originais de copyright e licença são preservados.

> Nota: Este é um fork independente e não é afiliado nem endossado pelo Strata upstream.
