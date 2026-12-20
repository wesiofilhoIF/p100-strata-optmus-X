# Router 256 x 8: comparação

O patch 02 do Special acrescenta `native_router_topk` para 256 x 8 em `layer.cpp`, `verify.cpp` e `mtp.cpp`, incluindo chamadas para múltiplos tokens. A base atual já despacha a mesma geometria para `native_router_topk_logits` nos três pontos: `layer.cpp:426`, `verify.cpp:3456,3506`, `mtp.cpp:1728,2937`; o kernel recebe `[n,256]` e retorna `[n,8]` em `native_router.cu:307`. O seletor `q4_router_fast` restringe a forma a 256 x 8 e obedece às opções de exatidão do upstream (`q4_opt.hpp:63`).

A implementação atual informa que escolhe os mesmos experts que `router_top10`, mas os pesos diferem por arredondamento FP32. Isso não prova igualdade bit a bit com o Special: a comparação numérica e de empates em GPU continua pendente. Não se duplica o caminho já disponível; este commit é apenas verificação e não introduz switch nem altera comportamento.
