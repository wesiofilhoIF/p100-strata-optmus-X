# Entrada multimodal do Qwen4 35B A3B no fork (P100, sm_60)

Pedido (via outra sessão, com as palavras do usuário "Mande pra fazer em sequência depois da correção"): imagem, FP16 opcional, vídeo, áudio, nesta ordem, flags desligadas por padrão, commits locais por assunto, sem push. Esta página é atualizada a cada etapa. **Sem P100 e sem modelo neste host: nada abaixo foi executado em GPU; as estimativas de tempo/VRAM vêm da pesquisa citada no pedido, não foram medidas.**

| Etapa | Estado |
|---|---|
| 1. Imagem (strata-vision GPU, sm_60) | compila e passa nas checagens estáticas; **não executado em GPU** |
| 2. Soma FP16 opt-in na torre de visão | não iniciada |
| 3. Vídeo (PR #8095 do Niko1221/Strata) | não iniciada: exige baixar código externo e conferir a licença; aguardando autorização |
| 4. Áudio via Parakeet (sherpa-onnx) | não iniciada |

## Etapa 1 — imagem
- O leitor já existe no fork (`terminal/tools/vision`, torre própria, `own/vit_gpu.cu`; `docs/QWEN4_35B.md` §10). O caminho CUDA não usa `wmma`/`dp4a`: os `__builtin_amdgcn_wmma_*` do arquivo ficam só no ramo HIP, e `vit_gpu.cu` já reconhece Pascal (`major == 6`) para escolher o bloco de scores maior.
- O padrão do CMake é `CMAKE_CUDA_ARCHITECTURES=native`, o que neste host (sem P100) escolheria a placa errada ou nenhuma. Novo `terminal/tools/vision/build_sm60.sh` fixa `60`, CUDA 12.8 e g++-14, compila `strata-vision` com `-DSTRATA_VISION_CUDA=ON` e verifica: só imagem `sm_60`, zero instruções HMMA/IMMA/BMMA/DMMA/IDP/BF16 no SASS. Resultado aqui: OK (`strata-vision` com 1 cubin `sm_60`; liga em `libcublas.so.12`, `libcudart.so.12`).
- Modelo do leitor: `mmproj-F16.gguf` do `unsloth/Qwen4-35B-A3B-GGUF` (899 283 584 bytes, SHA-256 `71f3cbc1…0160`) já consta em `terminal/setup.py` com tamanho e hash; **não foi baixado** (download precisa de autorização).
- Leitor na GPU em vez da CPU: com 16 GB de RAM o da CPU custa ~0,9 GB residentes. O comportamento "sob demanda, libera após 120 s" é do motor/servidor e **não foi verificado** aqui.
- **Falta (só com a P100 + modelo):** rodar `strata-vision --mmproj mmproj-F16.gguf --gpu` numa imagem, comparar com a torre CPU (`own/compare_towers.py`, `own/gate_gpu.py`) e medir tempo e VRAM.

## Estado ao fim da sessão (21/12/2026)
Etapa 1 enviada ao `origin/main` a pedido do dono ("Suba o git ... tá no limite do mensal"). Etapas 2, 3 e 4 ficam para a próxima sessão; a 3 precisa de autorização para obter o PR #8095 e conferir a licença antes de portar qualquer código.

