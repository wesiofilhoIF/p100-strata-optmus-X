[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](ROADMAP.pt-BR.md)

[← Back to the README](../README.md)
# Roadmap

- [x] Port and rebase community `sm_60` kernels onto Strata `v0.2.41`
- [x] Compile `q4_lite` / `sm_60` with CUDA 12.8 and run CPU tests (`nv_defaults_test`, `strata_optmus_cli_test` 202/202)
- [x] Integrate optional NemoChonk P100 target and NVFP4 kernels
- [x] Test/UBSan cleanup of the CPU components: `ctest --preset p100-optmus-cpu-san` (ASan + UBSan, UBSan non-recoverable; CPU paths only, GPU paths not covered) passes 262/262 (252 run, 10 skipped for missing hardware such as AVX-512)
- [x] Snapshot sanitization scan of the tracked files at `HEAD` (token-shaped strings, private keys, personal paths; full git history not scanned): clean
- [x] Hardware arrival (Tesla P100 PCIe 16 GB)
- [x] Live GPU validation & 16K `IQ3_XXS` greedy parity (`128/128` exact match vs fork `0.2.38`, `0` NVIDIA Xids)
- [x] Real benchmarks (`IQ3_XXS` 16K: `932.85 / 110.83 tok/s`; `IQ2_S` 16K 3× median: `942.62 / 119.01 tok/s`; `IQ2_S` 106K *Frankenstein*: `467.6 / 46.7 tok/s`, `5/5` recall (final sentence verbatim); `IQ2_S` 256K `INT8` (`211.8K` tok): `512.9 / 61.9 tok/s`, `9/9` exact; `IQ3_XXS` 61.9-min 1 Hz agentic endurance: `78` turns, `123,251` tok @ `50.3 tok/s` avg, `0` Xids)
- [x] Stock-driver matrix, 2026-12-31 (`580.196.11`, `250 W`, `IQ2_S` int8, n=1): 16K `946.65 / 114.83`, 40K `932.87 / 115.94`, 223K `890.39 / 114.34`, 256K tokens `879.42 / 118.85`. There is no explanation for the difference versus the earlier figures. [docs/P100_STOCK_DRIVER_2026-12-31.md](P100_STOCK_DRIVER_2026-12-31.md)
- [x] MITNC-1.0 license notice (`notices/P100-STRATA-SPECIAL-KERNELS.txt`) confirmed by owner for default-enabled ported kernels (`kq_dense_sm60.cuh`), and `g_hc_scratch` restored to separate per-class pairs in `engine/src/core/native_dense.cpp` for concurrent batch-serving & graph-capture safety
