[![English](https://img.shields.io/badge/lang-English-blue)](FEATURES.md)

[← Voltar ao README](../README.pt-BR.md)
# O que há dentro (vs. Strata upstream v0.2.35)

Todos os recursos abaixo são **desligados por padrão**:

- **Experts Pascal IQ2 / IQ3**
  - `STRATA_IQ_SM60_IMPL=xmad` com `STRATA_IQ_SM60_SMEM_GRID` e `STRATA_IQ_SM60_SMEM_SIGNS` opcionais (tabelas de consulta de codebook e sinais em memória compartilhada)
  - Backend alternativo `HFMA2` para gate/up, de `qr0n/p100-strata`, para testes A/B
- **Otimizações de prefill**
  - Perfil `STRATA_P100_PREFILL_FAST` para `sm_60`
  - `STRATA_PF_H2_SM60=1` para executar experts de prompt roteados como blocos `half2`
  - HGEMM `HFMA2` com split-K
- **Atenção e QSA**
  - Backend de decode `HFMA2` para cache KV INT8
  - Block scorers `HFMA2` para seleção QSA (prefill e decode)
- **Q8_0 e Hyper-Connections (HC)**
  - `STRATA_Q8_SM60_HFMA2` — produtos de blocos em FP16 para GEMV Q8_0
  - `STRATA_GR_Q8_SM60=12` — kernels `HFMA2` de HC com planos empacotados
- **Decodificação especulativa (MTP e DFlash2)**
  - `STRATA_MTP_HC_Q8=1` — cópias Q8_0 das projeções HC do bloco de rascunho
  - `STRATA_MTP_PENALTY=1` — rascunhos greedy com penalidade
  - Caminhos opcionais `HFMA2` / Q4 head para DFlash2
- **Extras de CPU (AVX2)**
  - Caminhos opcionais multi-token Q6 / Q8
  - `STRATA_NVFP4_AVX2_PACKED=1` para experts NVFP4 em CPU
- **Extras opcionais de `P100-Strata-Special-Kernels`**
  - **Kernels `sm_60` para NVFP4 (`type 40`)** via `STRATA_NVFP4_SM60=1` (voltados à geometria `flash_next`; não afetam Qwen4 `IQ3_XXS`)
  - **Alvo autônomo NemoChonk 95B (`strata-nemochonk-p100`)**, desligado por padrão (`-DSTRATA_BUILD_NEMOCHONK_P100=ON`). Somente CLI; `--dflash2` não está disponível nesta compilação (o código-fonte upstream não foi publicado).
