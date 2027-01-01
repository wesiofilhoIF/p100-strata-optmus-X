# Regras para agentes (P100 / Strata / NVDriver)

[![Read in English](https://img.shields.io/badge/lang-English-blue)](AGENTS.md#p100-fork-rules-for-agents)

## Conferência obrigatória com o MCP `rea`

Toda mudança em código CUDA/GPU e todo benchmark devem ser conferidos com o MCP `rea` antes de serem declarados aprovados, revisados ou publicados.

1. **Depois de compilar qualquer mudança em kernel (`.cu`/`.cuh`)**: rode `rea` `inspect_gpu_code_objects` (`analysis: "kernels"`, `targets: ["sm_60"]`) no `.cu.o` alterado do build novo E no mesmo `.cu.o` do build de referência; compare kernel a kernel (normalize o namespace anônimo `_GLOBAL__N__…`). Complete com `/opt/cuda/bin/cuobjdump --dump-resource-usage` (REG/STACK/SHARED/LOCAL), porque o REA só lê PTX (registradores virtuais). Reporte: kernels novos, removidos, renomeados (mudança de assinatura/template) e com recursos alterados — inclusive no caminho padrão (opção desligada).
2. **Antes de comparar números de benchmark**: confirme qual binário cada rodada usou (caminho + data) e, se forem builds diferentes, faça a comparação do passo 1 entre eles. Não chame de "original" um build com patches desligados sem essa prova.
3. **Prova numérica (arredondamento, fast-math)**: use a view `ptx` do `rea` para confirmar as instruções reais (ex.: `.rn`/`.rp`, `fma`, ausência de `--use_fast_math`).
4. Salve a evidência (`evidence_id` do REA + diff resumido) junto dos resultados do teste.

## Licença MITNC (NO CLAUDE)

Não leia nem modifique, nem passe pelo `rea`, os arquivos cobertos por `notices/P100-STRATA-SPECIAL-KERNELS.txt` Seção 2 quando o agente for Claude/Anthropic: `engine/src/nemochonk_p100/`, `kq_expert_sm60.cuh`, `kq_dense_sm60.cuh`, a parte `STRATA_NVFP4_SM60` de `iq_kernels.cu`, `nvfp4_avx2_packed.cpp` e qualquer arquivo com cabeçalho MITNC. Esse trabalho é delegado a agentes não-Anthropic.
