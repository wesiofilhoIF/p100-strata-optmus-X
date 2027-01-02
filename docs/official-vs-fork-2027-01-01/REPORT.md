[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](REPORT.pt-BR.md)

[← Back to the README](../../README.md)

# Strata 0.2.41 official vs P100 fork — speed only (2027-01-01)

This report compares **speed only**. It compares the unmodified official Strata 0.2.41 with the P100 fork on the same Tesla P100 16 GB. No accuracy, recall or quality results are published here.

## Setup

- **GPU:** Tesla P100 16 GB, NVIDIA driver 580.196.11, power limit 250 W.
- **Model:** Qwen4-35B-A3B, IQ2_S.
- **KV cache:** int8. **Speculative decoding:** MTP, spec 4.
- **Context:** 256K. **Generated:** 1,024 tokens per run.
- **Prompt sizes:** 16K, 40K, 223K (85% of 256K) and 256K tokens.
- **Runs:** 3 per arm and case with MTP, interleaved between the two arms; the table shows the median. Without MTP: 1 run per case (same build, speculative draft turned off).
- **Start temperature:** 63–64 °C.

## Results with MTP (median of 3 runs, tok/s)

| Context | Official prefill | Fork prefill | Prefill gain | Official decode | Fork decode | Decode gain |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 686.8 | 998.1 | +45.3% | 77.8 | 102.1 | +31.2% |
| 40K | 682.6 | 1,022.8 | +49.8% | 70.0 | 91.7 | +30.9% |
| 223K (85%) | 527.1 | 954.0 | +81.0% | 61.0 | 84.2 | +38.0% |
| 256K | 511.3 | 950.9 | +86.0% | 61.5 | 86.8 | +41.1% |

## Results without MTP (1 run, tok/s)

| Context | Official prefill | Fork prefill | Prefill gain | Official decode | Fork decode | Decode gain |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 694.6 | 1,002.7 | +44.4% | 55.2 | 69.5 | +25.9% |
| 40K | 684.9 | 1,034.4 | +51.0% | 54.6 | 67.6 | +23.6% |
| 223K (85%) | 530.5 | 964.8 | +81.9% | 47.5 | 62.6 | +31.9% |
| 256K | 512.2 | 953.7 | +86.2% | 46.5 | 62.3 | +34.0% |

## Charts

With MTP:

![Prefill with MTP: official vs fork](charts/en/prefill_mtp.png)

![Decode with MTP: official vs fork](charts/en/decode_mtp.png)

Without MTP:

![Prefill without MTP: official vs fork](charts/en/prefill_nomtp.png)

![Decode without MTP: official vs fork](charts/en/decode_nomtp.png)

Vector versions: [prefill with MTP](charts/en/prefill_mtp.svg) · [decode with MTP](charts/en/decode_mtp.svg) · [prefill without MTP](charts/en/prefill_nomtp.svg) · [decode without MTP](charts/en/decode_nomtp.svg)

## Conditions and caveats

- **Runs used ("n usados"):** 3 per cell with MTP and 1 per cell without MTP. "Used" includes flagged runs, such as those with thermal throttling. Flagged runs are marked in the CSV `flags` column.
- **Experts via mmap:** every valid run used "experts via mmap", because the host had little free RAM.
- **Temperature:** the 223K and 256K runs reached 80 °C with thermal throttling on both builds. The 40K runs reached 80 °C with throttling only on the official build. This holds with and without MTP.
- **Power limit:** the 250 W limit was reached in 20 runs (16 official, 4 fork).
- **Failed runs:** 8 runs without MTP exited with an error (`rc=2`) — 4 official and 4 fork — and each finished in less than 1 second (0.5–0.7 s in `elapsed_s`). Each failed case was then re-run once: the CSV contains the successful re-runs as `nomtp2_r1` rows, and the tables above show those re-runs, not the failures.
- **16K decode vs the older test:** the fork reads 102.1 tok/s in this test and 115 tok/s in the older one ([data](../official-vs-fork/results.csv)); the generated token count (128 → 1,024), the measured MTP acceptance (0.838 → 0.623) and the start temperature (63 → 64 °C) changed together between the tests — `experts via mmap` was used in both, though only this CSV records it — so the cause of the difference is not verified.
- **Cause of the gains:** this report does not explain them. It measures one machine, one GPU and one model quant.

## Files

- [`results-speed.csv`](results-speed.csv): the 40 runs, configuration and speed/telemetry columns only.
- [`charts/en/`](charts/en/) (English) and [`charts/pt-BR/`](charts/pt-BR/) (Portuguese) charts, PNG and SVG.
