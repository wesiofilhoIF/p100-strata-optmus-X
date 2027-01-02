[![English](https://img.shields.io/badge/lang-English-blue)](OFFICIAL_VS_FORK_SUMMARY.md)

[← Voltar ao README](../README.pt-BR.md)
# Strata oficial vs fork P100

> **Nota:** os números abaixo são do teste antigo, que gerou **128 tokens** por rodada. Para o benchmark de 2027-01-01 (1.024 tokens por rodada, só velocidade), veja [official-vs-fork-2027-01-01/REPORT.pt-BR.md](official-vs-fork-2027-01-01/REPORT.pt-BR.md).

Comparação de velocidade entre o **Strata oficial** (tag `v0.2.41`, commit `b931c30`, sem alterações) e o **fork P100** (build `bench-0241-404`, otimizações para Pascal `sm_60`), rodando o mesmo modelo Qwen4 `IQ2_S` (`--kv int8`, MTP spec 4) na mesma Tesla P100 16 GB com o driver NVIDIA padrão `580.196.11` a `250 W`. Velocidade em tok/s (mediana das rodadas, maior é melhor):

![Prefill: oficial × fork](official-vs-fork/prefill_pt.svg)

![Decode: oficial × fork](official-vs-fork/decode_pt.svg)

| Cenário | Prefill oficial | Prefill fork | Ganho | Decode oficial | Decode fork | Ganho |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 662 | 940 | +42% | 88 | 115 | +31% |
| 40K | 657 | 962 | +46% | 94 | 118 | +26% |
| 223K (85%) | 504 | 888 | +76% | 80 | 114 | +43% |
| 256K | 487 | 869 | +78% | 87 | 106 | +22% |

No decode 16K, o fork marca 115 tok/s neste teste antigo e 102,1 tok/s no teste de 2027-01-01. Os dois testes mudaram várias coisas juntas — a contagem de tokens gerados (128 → 1.024), a aceitação medida do MTP (0,838 → 0,623) e a temperatura de início (63 → 64 °C) — e o uso de `experts via mmap` ocorreu nos dois, embora só o CSV novo o registre; a causa da diferença, portanto, não foi verificada.

Comparação completa, condições do teste, hashes das saídas e ressalvas: [docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md](official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md) · dados brutos de cada rodada: [docs/official-vs-fork/results.csv](official-vs-fork/results.csv).
