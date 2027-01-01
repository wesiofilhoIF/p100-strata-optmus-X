# Tesla P100 stock-driver matrix — 2026-12-31

These numbers were measured on the stock NVIDIA kernel module `580.196.11`, power limit `250.00 W`. They are a separate set from the earlier `nvidia_rs` results on this branch.

**There is no explanation for the difference versus the earlier published figures.** Driver, power limit, thermal policy, fan curve, prompt, and in some cases the recorded binary all differ. These prefill and decode numbers are a measurement of this configuration.

## Setup

- GPU: Tesla P100 PCIe 16 GB
- Driver: stock NVIDIA kernel module `580.196.11`
- Power limit: `250.00 W`
- Binary: `build-0241-404-q4lite/strata`, sha256 `51d425b5592a524a4c709a6c2bd72e0b139f58a1ee17a0c59852e490b07be5c2`, mtime `2026-12-30 06:56:42 -0300`
- Model: Qwen4-35B-A3B `IQ2_S`, `--kv int8`, `--max-context 262144`, `--kv-resident 65536`, `--spec 4`, greedy, `128` new tokens, conversation cache off
- One run per scenario. No variance was measured.
- Fan: the machine's normal curve, `60:30, 66:45, 70:60, 74:80, 78:100`. The blower was not forced to 100% for the whole matrix. On the 16K run the recorded duty peaked at 75%. On the 40K run it peaked at 83.4%. The 223K and 256K runs reached 100% after 78 °C.
- The 256K prompt is the 111K prompt repeated to 256000 tokens. The run processed `255999` prompt tokens.

REA inventory of the measured binary, before this publication: sha256 `51d425b5592a524a4c709a6c2bd72e0b139f58a1ee17a0c59852e490b07be5c2`, 127 GPU code objects, target `sm_60`. Evidence `ev_715ad6a2076903443f131ae8b6f1a233d7eca09f8481371b650ba610deca9b30`, summary view `ev_02961908ca8bd1bc8e75d57670299cfabafab22f7871f90f1f4a5eec355dcddf`. Kernels were not decoded. This matrix did not rebuild the binary.

## Results

Values are the text of [`data/p100-stock-2026-12-31/results.csv`](data/p100-stock-2026-12-31/results.csv).

| Scenario | Prompt tokens | Prefill tok/s | Decode tok/s | MTP | Peak °C | Busy clock min/med MHz | Peak W | VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16K / 256K | 15999 | 946.65 | 114.83 | 0.838 | 71 | 1189/1328 | 246.2 | 15035 |
| 40K / 256K | 39999 | 932.87 | 115.94 | 0.826 | 76 | 1303/1328 | 230.7 | 15035 |
| 223K / 256K (85%) | 222821 | 890.39 | 114.34 | 0.786 | 80 | 1101/1316 | 236.2 | 15047 |
| 256K tokens / 256K ctx | 255999 | 879.42 | 118.85 | 0.800 | 80 | 1126/1303 | 237.1 | 15047 |

All four runs returned rc=0 and kept `10240/10240` experts resident.

## Charts

![Prefill tok/s](media/p100-stock-2026-12-31/prefill_en.png)

![Prefill tok/s, PT-BR](media/p100-stock-2026-12-31/prefill_pt.png)

![Decode tok/s](media/p100-stock-2026-12-31/decode_en.png)

![Decode tok/s, PT-BR](media/p100-stock-2026-12-31/decode_pt.png)

Temperature and clock:

- 16K: [English](media/p100-stock-2026-12-31/gpu_16k_en.png) · [PT-BR](media/p100-stock-2026-12-31/gpu_16k_pt.png)
- 40K: [English](media/p100-stock-2026-12-31/gpu_40k_en.png) · [PT-BR](media/p100-stock-2026-12-31/gpu_40k_pt.png)
- 223K: [English](media/p100-stock-2026-12-31/gpu_85pct_en.png) · [PT-BR](media/p100-stock-2026-12-31/gpu_85pct_pt.png)
- 256K: [English](media/p100-stock-2026-12-31/gpu_256k_en.png) · [PT-BR](media/p100-stock-2026-12-31/gpu_256k_pt.png)

Raw GPU samples: [`16k.gpu.csv`](data/p100-stock-2026-12-31/16k.gpu.csv), [`40k.gpu.csv`](data/p100-stock-2026-12-31/40k.gpu.csv), [`85pct.gpu.csv`](data/p100-stock-2026-12-31/85pct.gpu.csv), [`256k.gpu.csv`](data/p100-stock-2026-12-31/256k.gpu.csv).

## Scope

- The earlier `211,848`-token result of `512.9` tok/s prefill / `61.9` tok/s decode stays published. That run used another prompt, `nvidia_rs`, `210 W`, and the SoftCeiling configuration then published.
- These rows are a separate measurement. There is no explanation on this page for why the stock-driver prefill differs from those earlier long-context figures.
- Decode covers `128` tokens, about `1.1 s` per run.
