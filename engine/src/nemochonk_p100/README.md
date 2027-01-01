# strata-nemochonk-p100

NemoChonk-Nano-95B-A7B for the Tesla P100 (cc 6.0). Built only with `-DSTRATA_BUILD_NEMOCHONK_P100=ON` (CUDA 12, sm_60).

Source: files in this directory come from upstream `nemochonk-95b-ud-q4-k-xl/` and `nemochonk-95b-ud-q8-k-xl/` of
zzzprojectpage/P100-Strata-Special-Kernels at commit `eb3d2e474` (MIT License). The upstream repository adopted
MIT + NO CLAUDE License (MITNC-1.0) at commit `86d5528` (`511a175` content); both license texts are in
`notices/P100-STRATA-SPECIAL-KERNELS.txt`.

| Files | Origin |
|---|---|
| `nc_cpu_mxfp4*`, `nc_engine.*`, `nc_gguf.hpp`, `nc_http_server.hpp`, `nc_kernels.*`, `nc_kquant_kernels.cu`, `include/.../dp4a.hpp` | Q4 bundle, unchanged |
| `nc_main.cpp` | Q4 bundle, unchanged |
| `nc_unit_test.cpp` | Q4 bundle, small fork adjustments |
| `nc_config.hpp`, `nc_tekken.hpp` | Q8 bundle, unchanged (the Q4 bundle does not include them) |
| `nc_elastic.hpp`, `nc_iq_tables.hpp`, `nc_safetensors.hpp`, `nc_sk_dispatch.cpp`, `nc_tekken_unicode.hpp` | Strata, commit a4ef6f0 |
| `nc_dflash2.hpp`, `nc_dflash2.cu` | Special-Kernels vendored engine/nemochonk, commit 511a175 (MITNC-1.0) |
| `CMakeLists.txt` | written for this fork |

It is kept apart from `src/nemochonk` because the bundle is based on a much older version of that engine: most of
its files conflict with v0.2.35, whose NemoChonk engine does not support the P100.

Not ported: the bundle's `server.py` / `nemochonk_dialect.py` changes and its tokenizer and draft-vocabulary tools, so
the Strata launcher does not start this engine. `--dflash2` now uses `nc_dflash2.{hpp,cu}` from commit `511a175`, not yet tested on GPU in this fork.

Nothing here has run on a P100 in this fork. The author's run uses `--conversation-cache-mib 16384`; with 16 GB of
system RAM that must be lowered, and most experts (about 76% in the author's run) live outside VRAM.
