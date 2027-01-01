[![English](https://img.shields.io/badge/lang-English-blue)](BUILDING.md)

[← Voltar ao README](../README.pt-BR.md)
# Compilando para `sm_60`

Requer **CUDA 12.8** (CUDA 13+ removeu o suporte a `sm_60`) e um compilador host compatível (por exemplo, `g++-14`).

Usando os presets CMake incluídos (`engine/CMakePresets.json`):

```bash
export PATH=/opt/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/opt/cuda-12.8/lib64

cd engine
cmake --preset p100-sm60
cmake --build --preset p100-sm60
ctest --preset p100-sm60
```

Para uma compilação CLI somente CPU (sem CUDA):

```bash
cd engine
cmake --preset p100-optmus-cpu
cmake --build --preset p100-optmus-cpu
ctest --preset p100-optmus-cpu
```

Flags explícitas equivalentes (se você quiser personalizar caminhos ou desativar NemoChonk):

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

Passe `-DSTRATA_BUILD_NEMOCHONK_P100=OFF` se quiser omitir o alvo autônomo `strata-nemochonk-p100` (ativado por padrão em compilações CUDA nativas com `STRATA_EXPERIMENTAL_SM60=ON`).

### Matriz de paridade P100 Day-1 e CI

- **`tools/p100_parity_matrix.py`**: executa a linha de base (todas as chaves experimentais removidas) contra cada chave opcional `sm_60` individualmente, verificando desvio de saída greedy, NaN/Inf e, opcionalmente, a diferença absoluta máxima de logits com `--dump-logits` (gera relatórios JSON e Markdown).
- **`.github/workflows/optmus-ci.yml`**: substitui os workflows herdados do upstream (que miravam runners do upstream/`sm_120`) por um workflow enxuto de CLI/testes/sintaxe em CPU mais um job manual de compilação CUDA 12.8 `sm_60`.
