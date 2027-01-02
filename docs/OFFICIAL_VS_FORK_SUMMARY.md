[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](OFFICIAL_VS_FORK_SUMMARY.pt-BR.md)

[← Back to the README](../README.md)
# Strata official vs fork P100

> **Note:** the numbers below are from the older test, which generated **128 tokens** per run. For the 2027-01-01 benchmark (1,024 tokens per run, speed only), see [official-vs-fork-2027-01-01/REPORT.md](official-vs-fork-2027-01-01/REPORT.md).

Speed comparison between the **official** Strata `v0.2.41` (tag `v0.2.41`, commit `b931c30`, unmodified) and the **P100 fork** (`bench-0241-404` build, Pascal `sm_60` optimizations), running the same Qwen4 `IQ2_S` model (`--kv int8`, MTP spec 4) on the same Tesla P100 16 GB with the stock NVIDIA driver `580.196.11` at `250 W`. Throughput in tok/s (median of runs, higher is better):

![Prefill: official vs fork](official-vs-fork/prefill_en.svg)

![Decode: official vs fork](official-vs-fork/decode_en.svg)

| Scenario | Prefill official | Prefill fork | Gain | Decode official | Decode fork | Gain |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 662 | 940 | +42% | 88 | 115 | +31% |
| 40K | 657 | 962 | +46% | 94 | 118 | +26% |
| 223K (85%) | 504 | 888 | +76% | 80 | 114 | +43% |
| 256K | 487 | 869 | +78% | 87 | 106 | +22% |

On 16K decode the fork reads 115 tok/s in this older test and 102.1 tok/s in the 2027-01-01 test. The two tests changed several things together — the generated token count (128 → 1,024), the measured MTP acceptance (0.838 → 0.623) and the start temperature (63 → 64 °C) — and `experts via mmap` was used in both, though only the new CSV records it; the cause of the difference is therefore not verified.

Full comparison, test conditions, output hashes, and caveats: [docs/official-vs-fork/P100_OFFICIAL_VS_FORK.md](official-vs-fork/P100_OFFICIAL_VS_FORK.md) · raw per-run data: [docs/official-vs-fork/results.csv](official-vs-fork/results.csv).
