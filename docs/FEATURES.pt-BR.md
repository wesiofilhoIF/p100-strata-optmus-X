[![English](https://img.shields.io/badge/lang-English-blue)](FEATURES.md)

[← Voltar ao README](../README.pt-BR.md)
# O que há dentro (vs. Strata upstream v0.2.41)

Na Tesla P100 (`sm_60`), a pilha verificada abaixo está **ativada por padrão** (`STRATA_SM60_PERF=0` ou `STRATA_DEFAULTS=026` desativa a tabela; cada chave individual pode ser substituída com `=0`):

- **Experts Pascal IQ2 / IQ3 e K-quant, além de GEMV denso**
  - `STRATA_IQ_SM60_IMPL=xmad` (ligada por padrão no GP100) com `STRATA_IQ_SM60_SMEM_GRID` e `STRATA_IQ_SM60_SMEM_SIGNS` opcionais (mantidas opcionais; A/B em 16K mostrou resultado neutro/mais lento sob carga térmica)
  - `STRATA_KQ_EXPERT_SM60=1` e `STRATA_KQ_DENSE_SM60=1` (`kq_dense_sm60.cuh`, XMAD de 16 bits em taxa máxima para Q4_K/Q5_K/Q6_K/Q4_0/IQ4_XS/IQ4_NL/Q8_0 denso + head)
  - Backend alternativo `HFMA2` para gate/up, de `qr0n/p100-strata`, para testes A/B
- **Otimizações de prefill**
  - Chaves `STRATA_P100_PREFILL_FAST` (ligadas por padrão no GP100; `=0` desativa)
  - `STRATA_PF_H2_SM60=1` (opcional) para executar experts de prompt roteados como blocos `half2`
  - `STRATA_HGEMM_SM60=3`: HGEMM denso nativo `HFMA2` + MoE split-K (formatos `q4_lite` + caminho FP16 `bf16`)
- **Compactação de VRAM e residência sem doorbell**
  - `STRATA_NATIVE_DENSE_ARENA=1`: único slab denso contíguo (elimina fragmentação de granulos CUDA de 2 MiB em 490 matrizes densas)
  - `STRATA_ROPE_TABLE_SKIP=1` (-5 a -32 MiB)
  - `STRATA_VERIFY_DEVICE_HITS=1`: planejamento de acertos no próprio dispositivo com todos os 10,240 experts residentes
- **Atenção e QSA**
  - `STRATA_ATTN_SM60_HFMA2=1` e `STRATA_PATTN_SM60=1` para decode e prefill com cache KV INT8
  - Block scorers `STRATA_SELECT_SIMT=3` / `STRATA_SCORES_DX_HFMA2=1` para seleção QSA
- **Q8_0 e Hyper-Connections (HC)**
  - `STRATA_Q8_INPLACE=1` + `STRATA_Q8_INPLACE_MIN_OUT=128` + `STRATA_Q8_SM60_EXACT=1` (120+ matrizes densas Q8_0 empacotadas in-place a +0 MiB de VRAM)
  - `STRATA_GR_Q8_SM60=12` — kernels `HFMA2` de HC com planos empacotados (+0 MiB de VRAM)
  - `STRATA_Q8_SM60_HFMA2` (opcional) — produtos de blocos em FP16 para GEMV Q8_0
- **Decodificação especulativa (MTP e DFlash2)**
  - `STRATA_MTP_HC_Q8=1`, `STRATA_MTP_PRIORITY=1`, `STRATA_MTP_FUSE_HEAD_GR=1`
  - `STRATA_MTP_PENALTY=1` (opcional) — rascunhos greedy com penalidade
  - Caminhos opcionais `HFMA2` / Q4 head para DFlash2
- **Extras de CPU (AVX2)**
  - Caminhos opcionais multi-token Q6 / Q8
  - `STRATA_NVFP4_AVX2_PACKED=1` para experts NVFP4 em CPU
- **Extras opcionais de `P100-Strata-Special-Kernels`**
  - **Kernels `sm_60` para NVFP4 (`type 40`)** via `STRATA_NVFP4_SM60=1` (voltados à geometria `flash_next`; não afetam Qwen4 `IQ3_XXS`)
  - **Alvo autônomo NemoChonk 95B (`strata-nemochonk-p100`)**, ligado por padrão em compilações CUDA nativas com `STRATA_EXPERIMENTAL_SM60=ON` e desligado caso contrário (`-DSTRATA_BUILD_NEMOCHONK_P100=ON/OFF` substitui); tem seu próprio binário/servidor via `--port`, não integrado ao launcher do Strata; `--dflash2 DIR` é compilado a partir de Special-Kernels 511a175 (MITNC-1.0; não testado em GPU neste fork).
