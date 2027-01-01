[![English](https://img.shields.io/badge/lang-English-blue)](ROADMAP.md)

[← Voltar ao README](../README.pt-BR.md)
# Roadmap

- [x] Portar e rebasear kernels comunitários `sm_60` sobre Strata `v0.2.35`
- [x] Compilar `q4_lite` / `sm_60` com CUDA 12.8 e executar testes de CPU
- [x] Integrar o alvo opcional NemoChonk P100 e os kernels NVFP4
- [x] Limpeza de testes/UBSan nos componentes de CPU: `ctest --preset p100-optmus-cpu-san` (ASan + UBSan, UBSan não recuperável) passa 262/262 (252 executados, 10 ignorados por falta de hardware como AVX-512). Não coberto: caminhos de código de GPU, que exigem CUDA e uma Tesla P100
- [x] Varredura de sanitização de snapshot dos arquivos rastreados em `HEAD` (strings com formato de token, chaves privadas, caminhos pessoais): limpo. O histórico do git em si não foi verificado
- [ ] Decidir sobre os arquivos grandes em `docs/media` e `docs/bench-results` (licença Special-Kernels já confirmada em `p100-optmus-0241-special-mitnc`)
- [x] Chegada do hardware (Tesla P100 PCIe 16 GB): chegou e foi usada na branch v0.2.41, não no código de `main`
- [ ] Testes de paridade e corretude em GPU (cada flag opcional vs. linha de base padrão): algumas execuções de paridade greedy foram feitas na branch v0.2.41; a matriz completa não
- [ ] Benchmarks reais (prefill / decode / VRAM / RAM do host) e ajuste: os primeiros benchmarks estão na branch v0.2.41; o ajuste ainda está em aberto
