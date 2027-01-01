# Strata 0.2.41 em uma Tesla P100: oficial × fork

[![Read in English](https://img.shields.io/badge/lang-English-blue)](P100_OFFICIAL_VS_FORK.md)

Comparação de velocidade entre a versão **oficial** do Strata (tag v0.2.41) e um **fork** otimizado para a P100 (GPU Pascal de 16 GB), rodando o mesmo modelo, no mesmo computador e nas mesmas condições.

> **Nota:** esta comparação gerou **128 tokens** por rodada e usou **experts via mmap**. Para o benchmark de velocidade de 2027-01-01 (1.024 tokens por rodada, só velocidade), veja [o relatório de 2027-01-01](../official-vs-fork-2027-01-01/REPORT.pt-BR.md).

## O que foi comparado

- **Strata oficial**: tag v0.2.41, commit `b931c30`, sem alterações.
- **Fork P100**: build do fork `bench-0241-404`, com otimizações específicas para Pascal (sm_60).
- **Modelo**: Qwen4, quantização IQ2_S, com decodificação especulativa (MTP, spec 4) e cache KV em int8.
- **Medidas**: velocidade em tokens por segundo (tok/s) em duas fases:
  - **Prefill** (leitura do texto de entrada): quanto tempo leva para processar o contexto.
  - **Decode** (escrita da resposta): quanto tempo leva para gerar os tokens da resposta.

## Gráficos

**Leitura do texto (prefill)**, tok/s, maior é melhor:

![Prefill: oficial × fork](prefill_pt.svg)

**Escrita da resposta (decode)**, tok/s, maior é melhor:

![Decode: oficial × fork](decode_pt.svg)

## Tabela de resultados

Valores são a **mediana** das rodadas, arredondados para inteiro e com os ganhos.

| Cenário | Rodadas | Prefill oficial | Prefill fork | Ganho | Decode oficial | Decode fork | Ganho |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16K | 3 | 662 | 940 | +42% | 88 | 115 | +31% |
| 40K | 3 | 657 | 962 | +46% | 94 | 118 | +26% |
| 223K (85%) | 1 | 504 | 888 | +76% | 80 | 114 | +43% |
| 256K | 1 | 487 | 869 | +78% | 87 | 106 | +22% |

Os valores brutos de cada rodada estão em `results.csv`.

## Condições do teste

- GPU: Tesla P100 16 GB, driver NVIDIA 580.196.11 (padrão, sem ajustes).
- Limite de potência: 250 W. Curva de ventoinha normal.
- Pacote do modelo: Qwen4 IQ2_S, o mesmo para os dois binários.
- Contexto: 256K, cache KV int8, MTP spec 4, 128 tokens gerados por teste.
- Variáveis de ambiente `STRATA_*`: nenhuma definida.
- Os dois binários foram alternados no mesmo script, com pausa de resfriamento entre as rodadas (GPU a 63 °C antes de cada início).
- Temperatura máxima nos casos longos: 80 °C nos dois.
- Clock mediano sob carga nos casos longos: oficial 1189 MHz, fork 1303 MHz.
- Pico instantâneo de potência: oficial 260 W, fork 250 W.
- Compilação do oficial: gcc 14, CUDA 12.8.61, `STRATA_EXPERIMENTAL_SM60=ON`, `STRATA_GEOMETRY=q4_lite`.

## Saídas (o texto gerado é igual?)

Foi comparado o hash (SHA-256 abreviado, 16 caracteres) do texto gerado em cada rodada:

| Cenário | Oficial | Fork |
|---|---|---|
| 16K | rodada 1: `b41ce596e6f757a0`; rodadas 2 e 3: `a8b1a2d18c7def9f` | `3e53d657faad1acb` nas 3 rodadas |
| 40K | `62234667a4deddaf` nas 3 rodadas | rodadas 1 e 2: `f4f0f3e61eef7db8`; rodada 3: `d8a61c5001cbb641` |
| 223K (85%) | `e7611b15d211c358` | `e7611b15d211c358` (**igual**) |
| 256K | `92a2d7172be364f5` | `92a2d7172be364f5` (**igual**) |

- Em **223K e 256K** as saídas são idênticas entre oficial e fork.
- Em **16K e 40K** as saídas divergem entre os dois binários, e também **variam entre repetições** do mesmo binário (no oficial em 16K, no fork em 40K). A divergência começa no token 74 em 16K e no token 41 em 40K.

## Por que o fork é mais rápido (pelo que os logs mostram)

Esta é a **causa provável**, não uma medida isolada. Os logs de cada rodada mostram:

1. **Mais otimizações ligadas para Pascal por padrão.** O log de inicialização do fork mostra `PASCAL_GP100: 52 exact speed switches on by default`. O oficial mostra `9`. São chaves de otimização para a P100 que já vêm ligadas.

2. **Multiplicação de matrizes em meia precisão (FP16/HFMA2) no prefill.** O fork registra `Tesla P100 native HFMA2 dense cublasHgemm + in-place widen active` e `DMA-free Split-K HFMA2 MoE active`. Essas linhas não aparecem no log do oficial.

3. **Sem transferência de experts para a GPU no prefill.** Experts são os blocos de pesos do modelo (MoE). Quando não ficam residentes na VRAM, são enviados da memória do sistema para a GPU por DMA durante a execução. Os logs contam essas cópias:

   | Cenário | Oficial: experts copiados por DMA no prefill | Fork |
   |---|---:|---:|
   | 16K (rodada 1) | 6.664 | 0 |
   | 223K (85%) | **92.510** | 0 |
   | 256K | 106.155 | 0 |

   No fork, o conjunto residente na VRAM é maior (520.570 contra 434.224 no caso de 223K), e as cópias desaparecem.

**Ressalva de precisão.** O log do fork também diz que um dos caminhos (`STRATA_GR_Q8_SM60=12`, pesos Q8_0 reorganizados) usa produtos em FP16 e que *não é bit a bit igual* aos kernels exatos. Isso pode explicar a divergência de saída em 16K e 40K, mas **não foi verificado**.

## O que NÃO foi feito ou medido

- **O efeito de cada otimização não foi medido separadamente.** Não sabemos quanto vem de cada uma das 52 chaves, do HFMA2 ou da ausência de cópias de experts.
- **Os casos longos (223K e 256K) têm 1 rodada só.** Os números de 16K e 40K têm 3 rodadas, mas a variação entre elas é pequena.
- **Não houve comparação kernel a kernel dos binários** (só o inventário do binário oficial foi feito).
- Não há dados de outros modelos nem de outras GPUs.

## Binários

| Binário | SHA-256 (abreviado) | Origem |
|---|---|---|
| Oficial | `510460a9cdb882c8…` | Strata tag v0.2.41, commit `b931c30` |
| Fork P100 | `51d425b5592a524a…` | build do fork de 30/12/2026 (commit do fork não registrado) |

