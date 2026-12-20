# Verificação DP4A sm_60

Base: 7db50583baa0cb355bcb156cd51651260c771546. O fallback em `engine/include/strata/kernels/dp4a.hpp` usa quatro instruções `vmad` em blocos asm individuais encadeados; a dependência entre entradas e saída é visível ao compilador. A correção histórica adf7324fe896bda43487ce9df6a891e895f5afa2 já integra a ancestralidade e foi substituída pela implementação atual em 27e86c2b6375f354c2faa514b9d45ccbfd1632c7. Nenhuma alteração funcional ou switch é necessária para esta verificação.

Esta inspeção não demonstra paridade numérica em GPU: executar `terminal/tools/sm60_dp4a_alias_check.cu` e `sm60_dp4a_check.cu` na P100, compilados para sm_60 com CUDA 12.8, e exigir zero divergências.
