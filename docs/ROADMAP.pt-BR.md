[![English](https://img.shields.io/badge/lang-English-blue)](ROADMAP.md)

[← Voltar ao README](../README.pt-BR.md)
# Roadmap

- [x] Portar e rebasear kernels comunitários `sm_60` sobre Strata `v0.2.41`
- [x] Compilar `q4_lite` / `sm_60` com CUDA 12.8 e executar testes de CPU (`nv_defaults_test`, `strata_optmus_cli_test` 202/202)
- [x] Integrar o alvo opcional NemoChonk P100 e os kernels NVFP4
- [x] Limpeza de testes/UBSan nos componentes de CPU: `ctest --preset p100-optmus-cpu-san` (ASan + UBSan, UBSan não recuperável; apenas caminhos de CPU, caminhos de GPU não cobertos) passa 262/262 (252 executados, 10 ignorados por falta de hardware como AVX-512)
- [x] Varredura de sanitização de snapshot dos arquivos rastreados em `HEAD` (strings com formato de token, chaves privadas, caminhos pessoais; histórico completo do git não verificado): limpo
- [x] Chegada do hardware (Tesla P100 PCIe 16 GB)
- [x] Validação ao vivo em GPU e paridade greedy 16K `IQ3_XXS` (`128/128` correspondência exata contra fork `0.2.38`, `0` Xids da NVIDIA)
- [x] Benchmarks reais (`IQ3_XXS` 16K: `932.85 / 110.83 tok/s`; `IQ2_S` 16K mediana 3×: `942.62 / 119.01 tok/s`; `IQ2_S` 106K *Frankenstein*: `467.6 / 46.7 tok/s`, `5/5` de acerto (frase final exata); `IQ2_S` 256K `INT8` (`211.8K` tok): `512.9 / 61.9 tok/s`, `9/9` exato; resistência agêntica de 61.9 min @ 1 Hz com `IQ3_XXS`: `78` turnos, `123,251` tok a `50.3 tok/s` de média, `0` Xids)
- [x] Matriz com driver padrão, 2026-12-31 (`580.196.11`, `250 W`, `IQ2_S` int8, n=1): 16K `946.65 / 114.83`, 40K `932.87 / 115.94`, 223K `890.39 / 114.34`, 256K tokens `879.42 / 118.85`. Não há explicação para a diferença em relação aos números anteriores. [docs/P100_STOCK_DRIVER_2026-12-31.md](P100_STOCK_DRIVER_2026-12-31.md)
- [x] Aviso de licença MITNC-1.0 (`notices/P100-STRATA-SPECIAL-KERNELS.txt`) confirmado pelo proprietário para os kernels portados ativados por padrão (`kq_dense_sm60.cuh`), e `g_hc_scratch` restaurado para pares separados por classe em `engine/src/core/native_dense.cpp` para segurança em atendimento em lote concorrente e captura de graphs
