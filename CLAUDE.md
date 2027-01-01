# CLAUDE.md

## Read this first: files Claude must not touch (MITNC license, NO CLAUDE)

If you are Claude or any Anthropic model, do **not** read, search, print, diff, modify or pass through `rea` (or any other analysis tool) the files covered by `notices/P100-STRATA-SPECIAL-KERNELS.txt` Section 2:

- `engine/src/nemochonk_p100/`
- `kq_expert_sm60.cuh`
- `kq_dense_sm60.cuh`
- the `STRATA_NVFP4_SM60` part of `iq_kernels.cu`
- `nvfp4_avx2_packed.cpp`
- any file with an MITNC header

Keep recursive searches (`grep -r`, whole-repo reads) away from these paths. If a task needs them, stop and hand it to a non-Anthropic agent.

## Project rules

The general rules, including the mandatory `rea` check for CUDA changes and benchmarks, are in AGENTS.md:

@AGENTS.md
