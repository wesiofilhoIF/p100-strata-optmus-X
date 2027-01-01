[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](BUILDING.pt-BR.md)

[← Back to the README](../README.md)
# Building for `sm_60`

Requires **CUDA 12.8** (CUDA 13+ dropped `sm_60` support) and a compatible host compiler (e.g. `g++-14`).

Using the included CMake presets (`engine/CMakePresets.json`):

```bash
export PATH=/opt/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/opt/cuda-12.8/lib64

cd engine
cmake --preset p100-sm60
cmake --build --preset p100-sm60
ctest --preset p100-sm60
```

For a CPU-only CLI build (no CUDA required):

```bash
cd engine
cmake --preset p100-optmus-cpu
cmake --build --preset p100-optmus-cpu
ctest --preset p100-optmus-cpu
```

Equivalent explicit flags (if you want to customize paths or disable NemoChonk):

```bash
cmake -S engine -B build/sm60 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/opt/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCUDAToolkit_ROOT=/opt/cuda-12.8 \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_TESTS=ON

ninja -C build/sm60
```

Pass `-DSTRATA_BUILD_NEMOCHONK_P100=OFF` if you want to skip the standalone `strata-nemochonk-p100` target (enabled by default for native CUDA builds with `STRATA_EXPERIMENTAL_SM60=ON`).

### Day-1 P100 Parity Matrix & CI

- **`tools/p100_parity_matrix.py`**: runs the baseline (all experimental switches stripped) vs. each opt-in `sm_60` switch individually, checking greedy output drift, NaN/Inf, and optional `--dump-logits` max absolute diff (outputs JSON and Markdown reports).
- **`.github/workflows/optmus-ci.yml`**: replaces the inherited upstream workflows (which targeted upstream runners/`sm_120`) with a lean CPU CLI/test/syntax workflow plus a manual CUDA 12.8 `sm_60` compile job.
