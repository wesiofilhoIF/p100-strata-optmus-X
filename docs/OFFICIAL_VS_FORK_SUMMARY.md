[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](OFFICIAL_VS_FORK_SUMMARY.pt-BR.md)

[← Back to the README](../README.md)
# Strata official vs fork P100

Speed comparison between the **official** Strata `v0.2.41` (tag `v0.2.41`, commit `b931c30`, unmodified) and the **P100 fork** (`bench-0241-404` build, Pascal `sm_60` optimizations), running the same Qwen4 `IQ2_S` model (`--kv int8`, MTP spec 4) on the same Tesla P100 16 GB with the stock NVIDIA driver `580.196.11` at `250 W`. Throughput in tok/s (median of runs, higher is better):

![Prefill: official vs fork](official-vs-fork/prefill_en.svg)

![Decode: official vs fork](official-vs-fork/decode_en.svg)

| Scenario | Prefill official | Prefill fork | Gain | Decode official | Decode fork | Gain |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 662 | 940 | +42% | 88 | 115 | +31% |
| 40K | 657 | 962 | +46% | 94 | 118 | +26% |
| 223K (85%) | 504 | 888 | +76% | 80 | 114 | +43% |
| 256K | 487 | 869 | +78% | 87 | 106 | +22% |

Full comparison, test conditions, output hashes, and caveats: [docs/official-vs-fork/P100_OFFICIAL_VS_FORK.md](official-vs-fork/P100_OFFICIAL_VS_FORK.md) · raw per-run data: [docs/official-vs-fork/results.csv](official-vs-fork/results.csv).
