[![English](https://img.shields.io/badge/lang-English-blue)](REPORT.md)

[← Voltar ao README](../../README.pt-BR.md)

# Strata 0.2.41 oficial vs fork P100 — só velocidade (2027-01-01)

Este relatório compara **apenas velocidade**. Ele compara o Strata 0.2.41 oficial, sem alterações, com o fork P100 na mesma Tesla P100 16 GB. Nenhum resultado de acerto, agulhas ou qualidade é publicado aqui.

## Condições

- **GPU:** Tesla P100 16 GB, driver NVIDIA 580.196.11, limite de potência 250 W.
- **Modelo:** Qwen4-35B-A3B, IQ2_S.
- **Cache KV:** int8. **Decodificação especulativa:** MTP, spec 4.
- **Contexto:** 256K. **Gerados:** 1.024 tokens por rodada.
- **Tamanhos do prompt:** 16K, 40K, 223K (85% de 256K) e 256K tokens.
- **Rodadas:** 3 por braço e caso com MTP, intercaladas entre os dois braços; a tabela mostra a mediana. Sem MTP: 1 rodada por caso (mesmo build, com o rascunho especulativo desligado).
- **Temperatura de início:** 63–64 °C.

## Resultados com MTP (mediana de 3 rodadas, tok/s)

| Contexto | Prefill oficial | Prefill fork | Ganho no prefill | Decode oficial | Decode fork | Ganho no decode |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 686,8 | 998,1 | +45,3% | 77,8 | 102,1 | +31,2% |
| 40K | 682,6 | 1.022,8 | +49,8% | 70,0 | 91,7 | +30,9% |
| 223K (85%) | 527,1 | 954,0 | +81,0% | 61,0 | 84,2 | +38,0% |
| 256K | 511,3 | 950,9 | +86,0% | 61,5 | 86,8 | +41,1% |

## Resultados sem MTP (1 rodada, tok/s)

| Contexto | Prefill oficial | Prefill fork | Ganho no prefill | Decode oficial | Decode fork | Ganho no decode |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 694,6 | 1.002,7 | +44,4% | 55,2 | 69,5 | +25,9% |
| 40K | 684,9 | 1.034,4 | +51,0% | 54,6 | 67,6 | +23,6% |
| 223K (85%) | 530,5 | 964,8 | +81,9% | 47,5 | 62,6 | +31,9% |
| 256K | 512,2 | 953,7 | +86,2% | 46,5 | 62,3 | +34,0% |

## Gráficos

Com MTP:

![Prefill com MTP: oficial vs fork](charts/pt-BR/prefill_mtp.png)

![Decode com MTP: oficial vs fork](charts/pt-BR/decode_mtp.png)

Sem MTP:

![Prefill sem MTP: oficial vs fork](charts/pt-BR/prefill_nomtp.png)

![Decode sem MTP: oficial vs fork](charts/pt-BR/decode_nomtp.png)

Versões vetoriais: [prefill com MTP](charts/pt-BR/prefill_mtp.svg) · [decode com MTP](charts/pt-BR/decode_mtp.svg) · [prefill sem MTP](charts/pt-BR/prefill_nomtp.svg) · [decode sem MTP](charts/pt-BR/decode_nomtp.svg)

## Ressalvas

- **Rodadas usadas ("n usados"):** 3 por célula com MTP e 1 por célula sem MTP. "Usadas" inclui rodadas marcadas, como as com throttling térmico. As rodadas marcadas estão identificadas na coluna `flags` do CSV.
- **Experts via mmap:** todas as rodadas válidas usaram "experts via mmap", porque o host tinha pouca RAM livre.
- **Temperatura:** as rodadas de 223K e 256K bateram 80 °C com throttling térmico nos dois binários. As de 40K bateram 80 °C com throttling só no oficial. Isso vale com e sem MTP.
- **Limite de potência:** o limite de 250 W foi atingido em 20 rodadas (16 oficial, 4 fork).
- **Rodadas com falha:** 8 rodadas sem MTP terminaram com erro (`rc=2`) — 4 do oficial e 4 do fork — e cada uma saiu em menos de 1 segundo (0,5–0,7 s em `elapsed_s`). Cada caso com falha foi refeito uma vez: o CSV contém as rodadas refeitas com sucesso como linhas `nomtp2_r1`, e as tabelas acima mostram essas rodadas, não as falhas.
- **Decode 16K vs o teste antigo:** o fork marca 102,1 tok/s neste teste e 115 tok/s no teste antigo ([dados](../official-vs-fork/results.csv)); a contagem de tokens gerados (128 → 1.024), a aceitação medida do MTP (0,838 → 0,623) e a temperatura de início (63 → 64 °C) mudaram juntas entre os testes — o uso de `experts via mmap` ocorreu nos dois, embora só este CSV o registre — então a causa da diferença não foi verificada.
- **Causa dos ganhos:** este relatório não explica os ganhos. Ele mede uma máquina, uma GPU e uma quantização de modelo.

## Arquivos

- [`results-speed.csv`](results-speed.csv): as 40 rodadas, só com colunas de configuração e de velocidade/telemetria.
- [`charts/pt-BR/`](charts/pt-BR/) (português) e [`charts/en/`](charts/en/) (inglês): gráficos em PNG e SVG.
