# Correção dos 11 achados do Antigravity (AUD-01 … AUD-11)

Base: `cab1eab` (auditoria do Antigravity sobre `4fd725c`). Trabalho local, **nada foi enviado ao remoto**.
Host sem GPU NVIDIA: nenhuma afirmação de desempenho ou de execução CUDA/P100. Esta página é atualizada a cada etapa.

Legenda: **CORRIGIDO** = mudança + teste de regressão que falha no código antigo (teste de mutação feito); **PENDENTE** = ainda não tratado.

| ID | Prioridade | Estado | Commit |
|---|---|---|---|
| AUD-01 | P0 | CORRIGIDO | `d1ddad4` |
| AUD-05 | P0 | CORRIGIDO | `d3f4ef2` |
| AUD-04 | P0 | CORRIGIDO | `c24e57b` |
| AUD-02 | P0 | CORRIGIDO (validação final precisa de P100 + modelo IQ3_XXS) | `be9eac6` |
| AUD-08 | P1 | CORRIGIDO (no mesmo commit do AUD-02, ver nota) | `be9eac6` |
| AUD-06 | P1 | CORRIGIDO | `b81a198` |
| AUD-07 | P1 | PENDENTE | – |
| AUD-03 | P1 | PENDENTE | – |
| AUD-09 | P2 | PENDENTE | – |
| AUD-10 | P2 | PENDENTE | – |
| AUD-11 | P2 | PENDENTE | – |

## AUD-01 — `config set server.api_key` ecoava a chave
- **Investigação:** confirmado em `commands.cpp` (`config set` imprimia `norm_val` em texto e `--json`).
- **Correção:** chaves com nome de credencial (`is_secret_name`) imprimem `<redacted>`; a gravação em `config.toml` (0600) é inalterada; `--dry-run` não grava e também mascara. `config get server.api_key` continua explícito (comportamento documentado).
- **Teste:** `test_optmus_security.py` (texto, `--json`, `--dry-run`, persistência, chave não-secreta ainda ecoada).
- **Risco restante:** nenhum conhecido. P100: não.

## AUD-05 — processos órfãos e identidade de PID
- **Investigação:** confirmado: `stop` sinalizava só o PID do líder; `run_command_ex` matava só o filho direto no timeout; `cmdline_matches_state` casava por basename (`python3`); `starttime_ticks` vazio desativava a checagem; `instance.json` corrompido era descartado em silêncio; sem exclusão mútua.
- **Correção** (`process_mgr.cpp`, `hardware.cpp`, `cli_types.hpp`, `engine_resolver.cpp`):
  - `launch` em background grava `pgid` (o filho faz `setsid`; o pai falha se `setsid` falhar). `stop` só sinaliza `-pid` se `pid == pgid == sid` ainda valem **e** `starttime` confere; senão sinaliza só o PID verificado. Antes do `SIGKILL` re-verifica.
  - Identidade: a linha de comando precisa conter exatamente a assinatura gravada (caminho completo do `server.py`/motor) ou o `engine_bin` gravado; basename/`python3` não bastam. `starttime_ticks` vazio ⇒ `IdentityMismatch` (recusa).
  - Líder morto com membros vivos no grupo: `launch` recusa (exit 4) e `stop` os encerra **só** se todo membro provar pertencer ao grupo/sessão do líder morto e ser mais novo que ele; caso contrário recusa.
  - `instance.json` ilegível/corrompido: `launch` e `stop` falham com exit 4 e **não** apagam nem sobrescrevem.
  - `flock` em `instance.json.lock` (O_CLOEXEC, até ~5 s) em `launch` e `stop`; lançamentos simultâneos: só um vence.
  - `run_command_ex` cria grupo próprio (`setpgid`) e mata o grupo no timeout (benchmark com wrapper que forka não deixa neto).
- **Teste:** `test_optmus_process.py` (novo, `strata_optmus_process_test`): servidor falso → filho → neto teimosos; `stop` sem/ com `--force`; parada cooperativa; líder morto + órfãos; estado corrompido; sem starttime; assinatura genérica; estado forjado apontando para processo alheio; 4 launches concorrentes; timeout de benchmark. Um processo `python` espectador nunca é atingido. Falha no código antigo (verificado).
- **Limites:** foreground (`launch` sem background) não tem grupo próprio ⇒ só o PID é sinalizado (o grupo é o do terminal do usuário; sinalizá-lo seria perigoso). O `flock` é consultivo (protege só entre instâncias deste CLI).
- P100: não.

## AUD-04 — parser de métricas do benchmark
- **Investigação:** `find_line` parava na primeira linha começando por `prefill`/`decode`/`output`; confirmado.
- **Correção** (`bench.cpp`): todas as linhas candidatas são percorridas; só vale o formato estrito `<N> tokens in <X> ms -> <Y> tok/s [(time to first token <T> ms)]` (decimais simples, finitos, ≥ 0; sem `nan`/`inf`/expoente/hex; sem lixo no fim); a **última** linha válida de cada tipo vence; CRLF e stderr intercalado tolerados.
- **Teste:** `optmus_cli_test.cpp` (entrada do achado, logs mistos, fora de ordem, duplicadas, 10 formatos malformados) e `test_optmus_benchmark.py` (stub `diag`). O parser antigo falha no teste de CLI (verificado).
- P100: não.

## AUD-02 — `--dump-logits` e native packs
- **Investigação:** confirmado em `generate.cpp`: o cabeçalho é escrito com a 1ª linha e o caminho nativo nunca chega ao ponto de dump ⇒ arquivo de 0 bytes. `STRATA_DUMP_FIRST_LOGITS=<arq>` grava 1 linha `float32` crua (sem cabeçalho) na 1ª janela de verificação. O motor q36 não tem `--dump-logits`; tem `--dump-full-logits` (linhas cruas, `--max-new` linhas) e imprime `gen:` e `strata-q36: prompt …`.
- **Correção** (`tools/p100_parity_matrix.py`, sem mexer em kernel nem no motor): a matriz define também `STRATA_DUMP_FIRST_LOGITS` e compara o dump que tiver dados (`dump` ou `first`); `--logits-format q36` usa `--dump-full-logits`. Motor que rejeita a flag é reexecutado sem ela (tokens continuam comparados). Sem logits ⇒ `logits_verified=false`, coluna `n/a`, aviso **LOGITS NOT VERIFIED**; `--require-logits` transforma isso em falha. Nenhum logit é fabricado e a matriz não é pulada.
- **Teste:** `test_p100_parity_matrix.py` (modos `native`, `nologits`, `q36`, `bighdr`).
- **Ainda precisa de P100 + modelo IQ3_XXS real:** confirmar que `STRATA_DUMP_FIRST_LOGITS` realmente grava nesse caminho e calibrar `--logit-tol`. Comparar só a 1ª janela de um native pack é cobertura menor que por posição: está dito no relatório.

## AUD-08 — matriz de paridade (memória, falso positivo, argmax, q36)
- **Memória:** dumps validados por `stat` (cabeçalho × tamanho, limites `MAX_VOCAB`/`MAX_ROWS`, `--max-logits-bytes`, padrão 4 GiB) e lidos **em streaming, uma linha por vez** (numpy opcional; caminho stdlib idêntico). Teste: 2 dumps de ~144 MB com `RLIMIT_DATA` de 300 MB.
- **Falso NaN/Inf por nome de arquivo:** regex não casa `nan`/`inf` colados a `/ \ . - _` ou alfanuméricos, e os caminhos conhecidos (modelo, motor, tmp, extras) são removidos do texto antes. Palavra isolada (`inf scale clamped`) continua falhando.
- **Argmax:** mudança de argmax **falha** o caso (`argmax changed in N row(s)`); `--allow-argmax-flip` rebaixa a aviso (`warnings`).
- **q36:** `parse_perf` reconhece as duas formas de `strata-q36: prompt …` (inclusive MTP); `output:`/`gen:` usa a última linha bem formada.
- **Nota de processo:** AUD-02 e AUD-08 mexem nas mesmas funções do mesmo arquivo e foram para **um** commit (`be9eac6`) em vez de dois.
- P100: não para a lógica; a calibração de tolerância sim.

## AUD-06 — `is_secret_name` bloqueava `STRATA_PREFILL_YIELD_TOKENS`
- **Investigação:** confirmado (substring `TOKEN`); `BEARER`/`AUTH` não eram cobertos.
- **Correção:** regra por palavra (ver comentário em `engine_resolver.cpp`). Credenciais continuam protegidas (API_KEY, ACCESS/AUTH/BEARER/SESSION/REFRESH token, SECRET, PASSWORD, CREDENTIAL, AUTH…); contadores `*_TOKENS`, `PER_TOKEN`, `ONE_TOKEN`, `TOKEN_BUDGET` ficam visíveis.
- **Teste:** unitário (22 positivos, 16 negativos) + e2e (`runconfig.json` e dry-run). O teste e2e antigo do dry-run passava de forma vacuosa (instância viva ⇒ erro cedo): corrigido.
- P100: não.
