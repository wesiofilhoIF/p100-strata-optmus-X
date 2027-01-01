[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](ROADMAP.pt-BR.md)

[← Back to the README](../README.md)
# Roadmap

- [x] Port and rebase community `sm_60` kernels onto Strata `v0.2.35`
- [x] Compile `q4_lite` / `sm_60` with CUDA 12.8 and run CPU tests
- [x] Integrate optional NemoChonk P100 target and NVFP4 kernels
- [x] Test/UBSan cleanup of the CPU components: `ctest --preset p100-optmus-cpu-san` (ASan + UBSan, UBSan non-recoverable) passes 262/262 (252 run, 10 skipped for missing hardware such as AVX-512). Not covered: GPU code paths, which need CUDA and a Tesla P100
- [x] Snapshot sanitization scan of the tracked files at `HEAD` (token-shaped strings, private keys, personal paths): clean. The git history itself was not scanned
- [ ] Decide about the large `docs/media` and `docs/bench-results` files (Special-Kernels licence already confirmed on `p100-optmus-0241-special-mitnc`)
- [x] Hardware arrival (Tesla P100 PCIe 16 GB): arrived and used for the v0.2.41 branch, not for the code on `main`
- [ ] Parity & correctness testing on GPU (every opt-in flag vs. stock baseline): some greedy parity runs are done on the v0.2.41 branch; the full matrix is not
- [ ] Real benchmarks (prefill / decode / VRAM / host RAM) and tuning: first benchmarks are on the v0.2.41 branch; tuning is still open
