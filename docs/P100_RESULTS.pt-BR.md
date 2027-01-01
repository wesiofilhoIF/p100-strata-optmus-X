[![English](https://img.shields.io/badge/lang-English-blue)](P100_RESULTS.md)

[← Voltar ao README](../README.pt-BR.md)
# Resultados medidos (Tesla P100 PCIe 16 GB)

![Tesla P100 Consolidated Benchmark & 1-Hour Endurance Summary](media/p100-optmus-0241-final-summary.png)

![Resumo Consolidado de Benchmarks e Resistência 1h — Tesla P100 (PT-BR)](media/p100-optmus-0241-final-summary-ptbr.png)

<details open>
<summary><strong>Resumos para Leigos / Plain-Language Summaries (PT-BR & EN)</strong></summary>

![Resumo para Leigos — Tesla P100 (PT-BR)](media/p100-optmus-0241-resumo-leigos-ptbr.png)

![Plain-Language Summary — Tesla P100 (EN)](media/p100-optmus-0241-final-summary-simple.png)

</details>

Detalhamento completo, ressalvas térmicas, gráfico detalhado de 4 painéis ([docs/media/p100-optmus-0241-benchmarks.png](media/p100-optmus-0241-benchmarks.png)), SVG de auditoria agêntica de 5 turnos ([docs/media/p100-iq3xxs-0241-agentic.svg](media/p100-iq3xxs-0241-agentic.svg)) e CSVs brutos: [docs/P100_BENCHMARKS.md](P100_BENCHMARKS.md) · [p100-optmus-0241-benchmarks.csv](data/p100-optmus-0241-benchmarks.csv) · [p100-iq3xxs-0241-1h-agentic-turns.csv](data/p100-iq3xxs-0241-1h-agentic-turns.csv) · [p100-iq3xxs-0241-1h-telemetry-1hz.csv](data/p100-iq3xxs-0241-1h-telemetry-1hz.csv). Todas as diferenças em porcentagem comparam estritamente **configurações iguais em quantização, maçã com maçã**.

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
| **Fork `0.2.41` · `IQ3_XXS`** (auditoria OpenCode `a3f0c0952`) | **27.6K → 52.3K** | **812.6** (T1 frio) | **86.9 → 51.4** | **10,240 / 10,240** | 15,520 MiB total da placa (556 MiB livre p/ eng.) | 71–75 °C | 5 turnos · 15,459 tok · MTP 74.5% · 98.3%–99.8% acerto KV · [SVG](media/p100-iq3xxs-0241-agentic.svg) |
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
