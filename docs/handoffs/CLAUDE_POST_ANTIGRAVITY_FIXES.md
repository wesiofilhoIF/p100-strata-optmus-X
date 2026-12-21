# Correção dos 11 achados do Antigravity (AUD-01 … AUD-11)

Base: `cab1eab` (auditoria do Antigravity sobre `4fd725c`). Os 13 commits das AUD-01…11 foram enviados: `origin/main` = `85ec497` e o CI `optmus-ci` (run `50793012890`) passou nos 3 jobs automáticos (os 2 manuais ficaram `skipped`). A re-auditoria `ANTIGRAVITY_REAUDIT_85EC497.md` gerou os achados NEW-01…10, tratados na seção final; esses commits foram enviados ao `origin/main` a pedido do dono ("Suba o git", 21/12/2026); o CI deles deve ser conferido no GitHub Actions.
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
| AUD-07 | P1 | CORRIGIDO | `629fa4e` |
| AUD-03 | P1 | CORRIGIDO (empacotamento testado só por simulação; sem `makepkg -si`) | `59c2fad` |
| AUD-09 | P2 | CORRIGIDO | `5dcf71f` |
| AUD-10 | P2 | CORRIGIDO (dúvidas de procedência registradas abaixo) | `916e0c3` |
| AUD-11 | P2 | CORRIGIDO para o build sm_60-only; CI não foi disparado | `ecbb15c` |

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

## AUD-07 — `benchmark` não alinhado ao `launch`
- **Investigação:** confirmado em `cmd_benchmark`: o retorno/`cfg_err` de `load_config_file` era ignorado (TOML quebrado ⇒ defaults silenciosos); nenhuma flag de memória/GPU do `config.toml` ia para o motor; `is_regular_file(model)` recusava diretório Nemochonk; `--engine-bin` era ignorado no suite nemochonk; arquivos `synthetic-pp<N>.tokens`/`explicit.tokens` tinham nome fixo e não eram removidos; binário ausente dava exit 1.
- **Correção** (`commands.cpp`, `engine_resolver.cpp/.hpp`):
  - config inválida ⇒ exit 2 (JSON com `config_file`/`error` em `--json`), inclusive em `--dry-run`;
  - mesmas flags do `launch` (`--gpu`, `--vram-reserve-mib`, `--ram-keep-gib`, `--resident-budget-gib`, `--expert-cache`; nemochonk: `--gpu-ids`, `--vram-reserve-gb`), com `format_gib` compartilhado; uma flag explícita após `--` substitui a do config (sem duplicata); o relatório traz `effective_config` (sem segredos);
  - suite nemochonk aceita diretório ou shard e usa `--engine-bin`; arquivos de tokens com nome `…-<pid>-<tempo>.tokens` removidos ao sair (RAII, qualquer caminho); executável ausente/não executável ⇒ exit 3 (`missing_dependency`).
- **Teste:** `test_optmus_benchmark.py` (1c–1g). Falha no código antigo (verificado: flags ausentes).
- **Risco restante:** o motor real não foi executado com essas flags (sem GPU/modelo); a equivalência com `launch` é por construção e por teste do argv. P100: sim, para validar o efeito das flags.

## AUD-03 — portabilidade e dependências do pacote Arch
- **Investigação:** confirmado: com `STRATA_BUILD_TESTS=ON` sem `STRATA_PORTABLE`, `ggml-cpu` usa `-march=native` (15 ocorrências no `build.ninja` do `p100-sm60`); `gcc14` só em `optdepends`; sem aviso de `libcuda`/CUDA 12 em tempo de execução. `RUNPATH` do motor = `/opt/cuda-12.8/lib64` (conferido com `readelf` em instalação simulada).
- **Correção:** `PKGBUILD` usa `-DSTRATA_PORTABLE=ON` por padrão (`STRATA_OPTMUS_PORTABLE=on|off`; `off` avisa); `gcc14` virou `makedepends`; novo preset `p100-sm60-portable` (configurado e comparado: sem `-march=native`, só flags `-mavx2/-mfma/…`); o wrapper do motor roda `ldd`, sai com 3 e nomeia `libcuda.so.1`/`libcudart`/`libcublas` ausentes (testado numa instalação simulada em diretório temporário), e procura todo `/opt/cuda-12.*/lib64` (nunca 13+); `cmake` imprime aviso quando o build é `-march=native`; `.SRCINFO` regenerado e conferido contra `makepkg --printsrcinfo`; README documenta os requisitos.
- **Decisões:** `depends` continua estático. Testei `depends+=` dentro de `package()`: o `makepkg` o aplica ao `.PKGINFO`, mas `makepkg --printsrcinfo` também o avalia e vazaria a dependência CUDA para o `.SRCINFO`; por isso `nvidia-utils` segue em `optdepends` e a checagem é do wrapper. CUDA 13.x **não** foi adicionado. O toolkit CUDA 12.x em `/opt` não tem pacote Arch: é pré-requisito manual.
- **Teste:** `test_pkgbuild.py` (portável por padrão, gcc14, `.SRCINFO` em sincronia, wrapper). `makepkg -si`/`pacman -U` **não** foram executados.
- P100: não (o pacote com CUDA não foi gerado; só a instalação simulada do build já existente).

## AUD-09 — operações em arquivos privados
- **Investigação:** confirmado: `truncate_private_file` abria sem checar tipo/dono; `logs --clear` usava `file_exists` (segue symlink) e imprimia "cleared" para symlink quebrado; `cmd_logs` e `load_token_file` usavam `ifstream`/`is_regular_file`+`file_size`+leitura (corrida, FIFO/`/dev/zero` sem limite); `ensure_private_dir` usava `stat`+`chmod` por caminho.
- **Correção** (`xdg_paths.cpp/.hpp`, `commands.cpp`, `bench.cpp`): `truncate_private_file` com `O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK`, `fstat` (regular, uid == euid), `ftruncate`, `fchmod 0600`; `ENOENT` ⇒ "nothing to clear"; symlink ⇒ erro. `cmd_logs` abre o log com `O_NOFOLLOW`, valida regular/dono e lê por `FILE*` do mesmo descritor. `ensure_private_dir` usa um único descritor (`O_DIRECTORY`, `fstat`, `fchmod`). Novo `read_regular_file()` (um descritor, S_ISREG, limite de tamanho) usado por `read_text_file` e `--tokens-file`.
- **Teste:** `test_optmus_security.py` (9–12): symlink quebrado, log inexistente, diretório, FIFO sem travar, `/dev/zero`, arquivo grande, symlink que o usuário nomeou ainda é lido, tail e `--clear` com 0644. Falha no código antigo (verificado).
- **Limite:** `--tokens-file` e `config.toml` seguem symlinks de propósito (dotfiles); o log e o estado não. P100: não.

## AUD-10 — avisos de licença no pacote
- **Investigação:** confirmado: `strata_optmus.cmake` instalava só `LICENSE`, `P100-STRATA-SPECIAL-KERNELS.txt` e `QR0N-P100-STRATA.txt`.
- **Correção:** o componente `optmus` instala todo `notices/*.txt` (DFlash2 MIT, Inkling DFlash2 Apache-2.0, Qwen4 Apache-2.0) e a licença BSD-3-Clause do `zstd-dec` como `ZSTD-DEC-BSD-3-CLAUSE.txt`, byte a byte iguais (verificado com `cmp` numa instalação simulada), com `WARNING` se faltar algum. `test_pkgbuild.py` falha se um notice novo não for instalado.
- **Não feito (recomendações, sem ação):** `docs/bench-results` (41,5 MiB) e `docs/media/pagoda-preview.webp` (9,6 MiB) seguem no repositório; não reescrevi histórico nem apaguei nada. Não alterei nenhuma licença original. **Dúvidas de procedência pendentes:** o texto dos notices foi herdado do snapshot do Strata e não foi reconferido na origem; não confirmei se os arquivos de teste do Qwen4 e os pesos do Inkling são realmente redistribuídos neste pacote (os avisos são instalados por precaução). `pkgver` do PKGBUILD é estático e é atualizado pela função `pkgver()` no `makepkg`.
- P100: não.

## AUD-11 — `STRATA_CUBLASLT_MXFP8` em build sm_60
- **Investigação:** confirmado: `cuda.cmake` definia `STRATA_CUBLASLT_MXFP8=1` e linkava `CUDA::cublasLt` para qualquer CUDA ≥ 12.8, inclusive com `CMAKE_CUDA_ARCHITECTURES=60`. O macro também protege o caminho Ampere-int8 (`gemm_ampere_i8.cuh`), por isso **não** o amarrei a sm_100+.
- **Correção:** o macro só é definido se alguma arquitetura da lista for sm_75+ (ou `native`/`all`); um build só com arquiteturas < sm_75 (o `p100-sm60`) não o recebe e imprime uma linha de status. Builds com sm_75+ não mudam.
- **Verificação real (CUDA 12.8, gcc-14, `-j6`, sem GPU):** reconfigurado `p100-sm60`, recompilados os 200 passos de `strata`/`strata-gguf` sem erro; 63 imagens `sm_60` no binário; `strata-optmus`, `strata_optmus_cli_test`, `ksigns_lut_sm60_test`, `h2_expert_layout_test` e os 8 testes `strata_optmus_*` passaram nessa árvore (10/10). Isto prova só compilação/link/testes de host: **nada rodou numa GPU**. O binário ainda lista `libcublasLt.so.12` como NEEDED (dependência transitiva do cuBLAS), então a vantagem prática é só não compilar caminhos mortos.
- **CI:** `optmus-ci.yml` agora usa `apt-get -o Acquire::Retries=5`; `cuda12_sm60_compile.sh` registra a versão do `g++-14` e recusa uma versão maior diferente de 14. Não fixei a versão exata do pacote apt (quebraria com atualizações de segurança). **Nenhum workflow remoto foi disparado.**
- P100: sim, para validar o desempenho/ausência de regressão do prefill sem o macro.

## Testes executados (ETAPA 11) — tudo no host, sem GPU
| Verificação | Resultado |
|---|---|
| `ctest -R optmus` em `p100-optmus-cpu` (cli, e2e, benchmark, security, process, pkgbuild, parity, parity sem numpy) | 8/8 passaram |
| `strata_optmus_cli_test` | 194 verificações, 0 falhas |
| Preset `p100-optmus-cpu-san` (ASan+UBSan), **suíte completa** (264 testes, 10 pulados por falta de AVX-512/hardware) | `ctest` saiu com 0; os 8 `strata_optmus_*` repetidos separadamente: 8/8 |
| Árvore CUDA 12.8 `p100-sm60` (recompilada inteira após o AUD-11) | build `strata`/`strata-gguf` sem erro; 63 imagens `sm_60`; 10/10 testes de host (`strata_optmus_*`, `ksigns_lut_sm60_test`, `h2_expert_layout_test`) |
| `python3 tools/check --only docs` | 7/7 |
| `python3 tools/check_vendored.py` | ok |
| `bash -n` (PKGBUILD, wrapper, script de CI), `py_compile` (testes e `p100_parity_matrix.py`), YAML do workflow | ok |
| `makepkg --printsrcinfo` × `.SRCINFO` | idêntico |

Testes de mutação (o teste novo falha no código antigo): AUD-02/08, 04, 05, 06, 07, 09. AUD-01 foi verificado pela reprodução do vazamento; AUD-03/10/11 são cobertos por teste estático e por inspeção do build/instalação simulada.

## Pendente / precisa de P100 ou de decisão
- **P100 física + modelo IQ3_XXS:** validação final dos dumps de logits (AUD-02), efeito real das flags de memória no benchmark (AUD-07), desempenho e correção do prefill sem MXFP8 (AUD-11). Nada disso foi executado.
- **Não executado:** `makepkg -si` / `pacman -U` (proibido), workflow remoto `cuda12-sm60-compile` e `cpu-sanitizers-full` (custo; sem autorização), build do pacote com CUDA (só instalação simulada de uma árvore existente).
- **Decisão do dono:** procedência e redistribuição dos notices (AUD-10); tamanho dos arquivos grandes do repositório (`docs/bench-results`, `pagoda-preview.webp`); exigência de `gcc14` para quem só quer o CLI CPU.
- **Delegação:** o Codex foi usado na fase anterior (revisão); nesta fase não houve delegação (o MCP do OpenCode falha com ENOENT e o OMP não foi acionado), todo o código foi escrito e revisado diretamente.
- **Push:** as AUD-01…11 foram enviadas em `85ec497` (autorizado pelo dono). Os commits da seção NEW-01…10 e da etapa 1 multimodal foram enviados em 21/12/2026 (autorizado pelo dono).

## Próximos passos (estado ao fim da sessão)
1. **Push (AUD-01…11) já feito** (`85ec497`, CI verde). **Push dos commits NEW-01…10 feito em 21/12/2026 (autorizado).**
2. Depois do próximo push: conferir o CI `optmus-ci` (`cli-and-tests`, `sanitizers-cli`, `docs`).
3. Com P100 física: rodar a matriz de paridade (AUD-02), `benchmark` com flags de memória (AUD-07) e comparar o prefill sem MXFP8 (AUD-11).
4. Decidir os itens do dono: procedência dos notices (AUD-10), arquivos grandes do repositório, `gcc14` como makedepend.
5. Reproduzir localmente: `cd engine && ctest --test-dir build/p100-optmus-cpu -R optmus`; CUDA sem GPU: `CUDA_ROOT=/opt/cuda-12.8 JOBS=6 .github/scripts/cuda12_sm60_compile.sh`.

## Re-auditoria do Antigravity (`85ec497`): NEW-01 … NEW-10
Fonte: `docs/handoffs/ANTIGRAVITY_REAUDIT_85EC497.md` (commit `2121f6f`). Cada achado foi conferido no código antes de mexer. Testes novos falham no código antigo onde indicado (mutação feita só para NEW-01/03/04).

| ID | Estado | Commit | O que mudou |
|---|---|---|---|
| NEW-01 | CORRIGIDO | parity | `--logits-format q36` não envia mais `--deterministic`/`--stats` (rejeitados por `q36_engine.cu` fora de `--serve`); o stub de teste agora rejeita as duas flags como o parser real; relatório avisa que `--dump-full-logits` pula o MTP. |
| NEW-02 | CORRIGIDO (sem teste direto) | process | pipe `O_CLOEXEC` de sincronização: o pai só sinaliza `-pid` depois que o filho executou `setsid()`; filho abandonado leva SIGKILL (não mais SIGTERM + `waitpid` sem limite). A janela da corrida não é reproduzível de forma determinística; validado pela suíte de processos e ASan. |
| NEW-03 | CORRIGIDO | parity | cobertura de 1 janela (`STRATA_DUMP_FIRST_LOGITS`) vira limitação explícita no JSON/Markdown e `logits_kinds_observed` lista o formato realmente lido. |
| NEW-04 | CORRIGIDO | parity | `--require-logits` sem `--dump-logits` é erro de uso (exit 2); baseline sem logits exigidos deixa de ser referência e os candidatos viram SKIP. |
| NEW-05 | CORRIGIDO | benchmark | `has_flag` aceita `--flag=valor`; `effective_config` é lido do argv realmente passado (override vence) e campos que a suíte não recebe são `null` (nemochonk lista `gpu`/`vram_reserve_gb`). |
| NEW-06 | CORRIGIDO | process | `load_instance_state` usa `lstat` + `O_NOFOLLOW`/`fstat`/dono; symlink (válido ou quebrado) → erro, `stop`/`launch` saem com 4 e o link é mantido. |
| NEW-07 | CORRIGIDO | bench | parser `strata-q36` aceita as duas formas reais (com e sem taxa do prompt; MTP), vale a última linha válida, números estritos; o trailer TTFT exige `)`. |
| NEW-08 | CORRIGIDO (parcial por leitura) | process | `stop` sempre toma o lock; `stop --dry-run` repete a recusa do modo real; PID reutilizado não bloqueia relançamento via `group_alive`; limpeza do foreground sob lock e só se o estado ainda for deste processo. |
| NEW-09 | CORRIGIDO | packaging | wrapper anexa (não antepõe) os diretórios CUDA, mantendo o `LD_LIBRARY_PATH` do usuário primeiro; `LC_ALL=C ldd`; README/PKGBUILD dizem que `gcc14` vem do AUR/chaotic-aur. Teste comportamental achou e corrigiu um bug antigo: com `pipefail`, `ldd` falhando num executável não dinâmico encerrava o wrapper em silêncio (`|| true`). |
| NEW-10 | CORRIGIDO | este arquivo | status de push/CI atualizado. |
| AUD-10 (extra) | PARCIAL → instalado | packaging | `engine/third_party/strata-ggml/LICENSE` passa a ser instalado como `GGML-MIT.txt`; procedência dos notices herdados continua decisão do dono. |

Validação local: `ctest -R optmus` 8/8 na árvore CPU e 8/8 sob ASan+UBSan; `strata_optmus_cli_test` 202 checks, 0 falhas. Não reexecutei o build CUDA nem a suíte completa de 264 testes (nenhuma mudança toca o motor CUDA). Sem P100: nada aqui afirma desempenho ou paridade numérica.

## Estado final da sessão (21/12/2026)
- Enviado: re-auditoria do Antigravity, correções NEW-01…10, script `build_sm60.sh` do leitor de imagem e o handoff `CLAUDE_MULTIMODAL_QWEN4.md` (só a etapa 1; etapas 2–4 não iniciadas).
- Não feito: nenhum teste em GPU, nenhum workflow manual remoto, nenhum download de modelo ou de código externo (PR #8095 de vídeo continua pendente de autorização).
- Próximos passos: conferir o CI do push; com P100, rodar a matriz de paridade e o `strata-vision --gpu`; decidir vídeo (PR #8095, licença) e áudio (Parakeet).

