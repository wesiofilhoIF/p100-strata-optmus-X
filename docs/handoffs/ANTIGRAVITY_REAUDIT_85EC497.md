# Re-auditoria Independente (Antigravity) — Correções pós-`cab1eab` em `85ec497`

## Metadados do Handoff

- **Origem:** Antigravity (re-auditoria técnica independente, estritamente somente leitura no código)
- **Destinatário:** próximo agente / mantenedor responsável pelas correções finais pré-P100
- **SHA revisado:** `85ec4979d74588418a39735f307fbd4f04376774` (`HEAD` == `origin/main`)
- **Handoffs anteriores relacionados:** `docs/handoffs/ANTIGRAVITY_AUDIT_OPTMUS_X.md` (`cab1eab`), `docs/handoffs/CLAUDE_POST_ANTIGRAVITY_FIXES.md` (`85ec497`)
- **Estado do código:** **nenhum arquivo de código foi alterado**; apenas este handoff foi criado (ainda não commitado nem enviado ao remoto).
- **Ordem sugerida de correção para o próximo agente (sem P100):**
  1. **Alta:** `NEW-01` (`--logits-format q36` × parser de `q36_engine.cu`) e `NEW-02` (corrida `fork`/`setsid`/`kill(-pid)` + `waitpid` bloqueante em `launch_managed`).
  2. **Média:** `NEW-03` (aviso explícito de cobertura de 1 janela em `STRATA_DUMP_FIRST_LOGITS`), `NEW-04` (fluxo de `--require-logits`), `NEW-05` (`effective_config` e `--flag=valor` no `benchmark`), `NEW-06` (`load_instance_state` sem seguir symlinks em `instance.json`) e `NEW-07` (parser `strata-q36` MTP/validação no `bench.cpp` + `)` do trailer TTFT).
  3. **Baixa/higiene:** `NEW-08` (bordas de lock/dry-run/foreground/`StalePidReused` em `process_mgr.cpp`), `NEW-09` (ordem do `prepend_ld`, `LC_ALL=C ldd` no wrapper e nota sobre `gcc14` do AUR), `NEW-10` (atualizar `docs/handoffs/CLAUDE_POST_ANTIGRAVITY_FIXES.md`), e conferir `engine/third_party/strata-ggml/LICENSE` + procedência dos notices (`AUD-10`).

## 1. Identificação, data e estado do Git

- **Repositório:** `https://github.com/wesiofilhoIF/p100-strata-optmus-X`
- **SHA exato auditado:** `85ec4979d74588418a39735f307fbd4f04376774` (`HEAD` == `origin/main`)
- **Base comparada:** `cab1eab` → `85ec497` (13 commits, 26 arquivos alterados, `+1660 / -253` linhas)
- **Documentos de referência:** `AGENTS.md`, `docs/handoffs/ANTIGRAVITY_AUDIT_OPTMUS_X.md`, `docs/handoffs/CLAUDE_POST_ANTIGRAVITY_FIXES.md`
- **Data:** 2026-12-21
- **Estado inicial do Git:** `## main...origin/main` completamente limpo (nenhuma alteração local não commitada).
- **Estado final do Git:** apenas 1 arquivo novo não rastreado (`docs/handoffs/ANTIGRAVITY_REAUDIT_85EC497.md`). Nenhum arquivo de código, teste, pacote ou handoff anterior foi modificado; **nenhum commit e nenhum push foram feitos**.
- **Ambiente auditor:** Arch/CachyOS Linux, 15–16 GB RAM (~5,9 GiB disponíveis e 8,8 GiB em swap no início), GCC 16 padrão + GCC 14 (`/usr/bin/g++-14`), CUDA 12.8 (`/opt/cuda-12.8`), sem GPU NVIDIA e sem `libcuda.so.1`.

---

## 2. Resumo executivo (em português simples)

As correções que o Claude publicou entre `cab1eab` e `85ec497` foram bem feitas, organizadas por commit e resolveram de verdade grande parte do que foi apontado na primeira auditoria. Os 8 testes da CLI passam tanto no build comum quanto sob ASan+UBSan, o código de documentação passa 7/7, o manifesto de código vendorizado está íntegro e o CI automático do GitHub Actions está verde em `85ec497`.

Mesmo assim, **nem tudo que o handoff do Claude marcou como "CORRIGIDO" está realmente fechado**:

- Dos **11 achados antigos (`AUD-01` … `AUD-11`)**, **4 foram confirmados como resolvidos** (`AUD-01`, `AUD-06`, `AUD-08` e `AUD-11` no escopo de build `sm_60`/script) e **7 ficaram como parciais** (`AUD-02`, `AUD-03`, `AUD-04`, `AUD-05`, `AUD-07`, `AUD-09` e `AUD-10`). Nenhum ficou totalmente sem tratamento.
- Ao comparar o código atual com os parsers e contratos reais do motor (e testar com stubs mais fiéis ao que o motor aceita e imprime), apareceram **10 achados novos** (`NEW-01` … `NEW-10`): **2 altos**, **5 médios** e **3 baixos**. **6 deles foram reproduzidos ao vivo** em diretórios isolados `/tmp`.

Os pontos mais importantes para resolver antes da chegada da Tesla P100 são:

1. **A matriz de paridade com `--logits-format q36` quebra no motor `q36` real** (`NEW-01`, reproduzido): ela manda `--deterministic` e `--stats`, mas o parser real de `q36_engine.cu` rejeita essas flags fora de `--serve`.
2. **Corrida ao matar o filho se `read_proc_starttime` ou a gravação do estado falhar logo após `fork()`** (`NEW-02`, inferido por leitura): `launch_managed` manda `kill(-pid)` antes de garantir que o filho já executou `setsid()`, e depois faz `waitpid` bloqueante sem timeout.
3. **Quando um *native pack* grava só 1 janela (`STRATA_DUMP_FIRST_LOGITS`), o relatório diz `Logits: VERIFIED` sem avisar que a cobertura é de apenas 1 janela** (`NEW-03`, reproduzido).
4. **`--require-logits` não falha em todos os casos devidos** (`NEW-04`, reproduzido): sem `--dump-logits`, ele passa em silêncio (`ok: true`); com `--dump-logits`, quando o baseline falha por falta de logits, os demais casos ainda são executados.
5. **`effective_config` no JSON do benchmark pode mentir** (`NEW-05`, reproduzido): quando você sobrescreve uma flag após `--`, o comando enviado ao motor usa o valor novo, mas `effective_config` continua mostrando o valor antigo do `config.toml`.
6. **`instance.json` ainda segue symlinks** (`NEW-06`, reproduzido): `status`, `stop` e `launch` leem o arquivo de estado por `load_instance_state()`, que não usa `O_NOFOLLOW`.
7. **O parser de métricas `strata-q36` no `benchmark` falha com saída MTP real** (`NEW-07`, reproduzido), retornando `no_metrics`.
8. **O handoff anterior do Claude ficou desatualizado após o push** (`NEW-10`): ainda diz que nada foi enviado ao remoto e que `origin/main` está em `cab1eab`.

> **Lembrete importante:** nada neste relatório representa teste real de desempenho, consumo de VRAM ou paridade numérica na Tesla P100. Todos os testes dinâmicos usaram stubs locais em CPU ou o build já existente sem GPU NVIDIA.

---

## 3. Tabela `AUD-01` a `AUD-11`

Classificações permitidas: `CONFIRMADO`, `PARCIAL`, `NÃO RESOLVIDO`, `NÃO VALIDÁVEL NESTE AMBIENTE`.

| ID | Classificação | Evidência verificada | Pendência / Limitação |
|---|---|---|---|
| **AUD-01** | **CONFIRMADO** | Commit `d1ddad4` mascara `is_secret_name(pos[0])` com `<redacted>` em `engine/src/optmus_cli/commands.cpp:850-852` (texto, `--json` e `--dry-run`). Testes em `engine/tests/optmus_cli/test_optmus_security.py` cobrem gravação no `0600`, não-gravação no `--dry-run` e eco normal de chaves não secretas. Passou em CPU e ASan+UBSan. | Riscos inerentes fora deste fix: passar o valor da chave na linha de comando ainda expõe o segredo no histórico do shell e em `/proc/<pid>/cmdline` durante a execução; `config get server.api_key` mostra o valor por design explícito. |
| **AUD-02** | **PARCIAL** | Commit `be9eac6` passou a definir `STRATA_DUMP_FIRST_LOGITS` em `tools/p100_parity_matrix.py:460-464`, aceitar dumps `dump`, `first` e `q36` (`--dump-full-logits`), reexecutar sem flag quando rejeitada e marcar `logits_verified=false` quando ausente. `generate.cpp:33327` e `generate.cpp:30505` realmente existem. | `--logits-format q36` quebra contra `q36_engine.cu` real por causa de `--deterministic` e `--stats` (`NEW-01`); `STRATA_DUMP_FIRST_LOGITS` (1 janela) aparece como `VERIFIED` sem aviso de cobertura parcial (`NEW-03`); `--require-logits` tem falha de fluxo (`NEW-04`); `q36_engine.cu:5614` desliga MTP quando `--dump-full-logits` está ativo; validação real de que `STRATA_DUMP_FIRST_LOGITS` grava na P100 exige a placa + IQ3_XXS. |
| **AUD-03** | **PARCIAL** | Commit `59c2fad`: `packaging/arch/PKGBUILD` agora usa `-DSTRATA_PORTABLE=ON` por padrão (`STRATA_OPTMUS_PORTABLE=on\|off`); `engine/build/p100-sm60-portable/build.ninja` confirma zero `-march=native` e flags base `-msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2` (compatíveis com Xeon X99 Haswell/Broadwell, com kernels AVX-512 isolados por arquivo e despachados em runtime); `.SRCINFO` bate com `makepkg --printsrcinfo`; simulação do wrapper em `/tmp` saiu com código `3` nomeando `libcuda.so.1`. | `gcc14` (do `chaotic-aur`/AUR, não dos repos oficiais) virou `makedepends` obrigatório até para build CPU-only (`NEW-09`); ordem de `prepend_ld` no wrapper coloca `/opt/cuda-12.*/lib64` antes do `CONFIGURED_CUDA_LIBDIR` e do `LD_LIBRARY_PATH` do usuário (`NEW-09`); `ldd` no wrapper roda sem `LC_ALL=C`; `makepkg -si` e runtime CUDA não foram executados; `CFLAGS`/`CXXFLAGS` de `/etc/makepkg.conf` podem influenciar o build real se o usuário não usar `--skipinteg`/ambiente limpo. |
| **AUD-04** | **PARCIAL** | Commit `c24e57b` corrigiu o caminho principal em `engine/src/optmus_cli/bench.cpp:31-115, 262-287`: agora percorre todas as linhas candidatas, usa validação estrita de decimais finitos não negativos, rejeita `nan`/`inf`/expoente/hex e escolhe a **última** linha válida de `prefill`, `decode` e `output`. Testado em `optmus_cli_test.cpp` e `test_optmus_benchmark.py`. | O ramo `strata-q36` em `engine/src/optmus_cli/bench.cpp:288-308` continuou usando `text.find()` (só a 1ª ocorrência), `std::sscanf` sem checar finitude/não-negatividade de `pms`/`gms` e não aceita o formato MTP real (`NEW-07`, reproduzido). O trailer `(time to first token <T> ms` em `bench.cpp:103-109` também não confere o `)` final. |
| **AUD-05** | **PARCIAL** | Commit `d3f4ef2` trouxe `setsid()` + `pgid`, `owns_group()`, `count_orphans()`, assinatura exata (sem match por basename/`python3`), recusa de `starttime_ticks` vazio, preservação de `instance.json` corrompido (exit 4), `flock` em `instance.json.lock` e `setpgid` + kill de grupo no timeout de `run_command_ex`. Todos os cenários de `test_optmus_process.py` passaram em CPU e ASan+UBSan. | Restam: (a) corrida `kill(-pid)` antes de `setsid()` + `waitpid` bloqueante em `launch_managed` (`NEW-02`); (b) `load_instance_state()` ainda segue symlinks em `instance.json` (`NEW-06`, reproduzido); (c) bordas de controle de lock/dry-run/foreground/StalePidReused (`NEW-08`). Limite conhecido e aceitável: no modo foreground, só o PID direto é sinalizado para não matar o terminal do usuário. |
| **AUD-06** | **CONFIRMADO** | Commit `b81a198` trocou a substring `"TOKEN"` por regra por palavra em `engine/src/optmus_cli/engine_resolver.cpp:103-143`, mantendo `STRATA_PREFILL_YIELD_TOKENS` visível e protegendo `STRATA_API_KEY`, `STRATA_AUTH_TOKEN`, `STRATA_BEARER` etc. Conferidas **todas as 22 variáveis `STRATA_*` reais do código** com `TOKEN\|KEY\|AUTH\|SECRET\|PASS`: apenas `STRATA_API_KEY` é filtrada e todas as 21 técnicas ficam visíveis. O teste antigo do `dry-run` deixou de passar de forma vazia. | Limite inerente de heurística por nome: nomes futuros podem gerar falso positivo (ex.: `STRATA_EOS_TOKEN`, `STRATA_DRAFT_TOKEN` se um dia virarem env vars) ou falso negativo (ex.: `STRATA_HF_TOKEN_V2`, `STRATA_JWT`, `STRATA_COOKIE`, `STRATA_CLIENT_KEY`, ou camelCase como `STRATA_accessToken`). Uma lista de nomes nunca garante cobertura universal de credenciais. |
| **AUD-07** | **PARCIAL** | Commit `629fa4e`: `config.toml` malformado retorna exit `2` (inclusive em `--dry-run`), flags `hardware.*` são encaminhadas como no `launch`, `--suite nemochonk` aceita diretório e `--engine-bin`, arquivos de tokens longos são únicos e limpos via RAII, e binário ausente retorna exit `3`. Passou em `test_optmus_benchmark.py`. | `effective_config` no JSON não reflete sobrescritas feitas após `--` e inclui campos não passados em `nemochonk`/`cpu` (`NEW-05`, reproduzido); `has_flag` não reconhece a forma `--flag=valor` (`NEW-05`); as flags repassadas pelo `benchmark` (`--stats`, `--vram-reserve-mib`, `--ram-keep-gib`, `--resident-budget-gib`, `--expert-cache`) não são aceitas por `q36_engine.cu` fora de `--serve`; validação real do efeito dessas flags exige P100 + modelo. |
| **AUD-08** | **CONFIRMADO** | Commit `be9eac6` em `tools/p100_parity_matrix.py`: validação por `stat` + `--max-logits-bytes` (padrão 4 GiB), leitura streaming linha a linha (testada com 2 dumps de ~144 MB sob `RLIMIT_DATA` de 300 MB, **com e sem numpy** — ambos passaram), regex `NONFINITE_WORD_RE` + remoção de caminhos antes do scan, falha por padrão quando `argmax_mismatch_rows > 0` (`--allow-argmax-flip` rebaixa a aviso) e `parse_perf` cobrindo as 2 formas de `strata-q36: prompt ...` (incluindo MTP). | Calibração real de `--logit-tol` continua pendente da Tesla P100 (o padrão `1e-2` segue corretamente marcado como `logit_tol_calibrated: false`). Detalhe menor: se o `stdout`/`stderr` contiver um nome de arquivo *não* passado em `--model`/`--engine` com `nan`/`inf` colado a delimitador, a regex cobre os casos comuns; palavras isoladas continuam falhando como desejado. |
| **AUD-09** | **PARCIAL** | Commit `5dcf71f`: `truncate_private_file` usa `O_NOFOLLOW\|O_CLOEXEC\|O_NONBLOCK` + `fstat` (`S_ISREG`, `uid`) + `ftruncate` + `fchmod 0600`; `cmd_logs` usa `lstat`, `O_NOFOLLOW`, `fstat` e `FILE*` do mesmo fd; `ensure_private_dir` usa um único descritor `O_DIRECTORY`; `read_regular_file()` impede bloqueio em FIFO e leitura infinita de `/dev/zero`. Todos os testes 9–12 passaram. | `load_instance_state()` em `engine/src/optmus_cli/process_mgr.cpp:255-262` ainda usa `file_exists()` + `read_text_file()` com `nofollow=false`, seguindo symlinks em `instance.json` (`NEW-06`, reproduzido em `status`). Além disso, `read_regular_file` é chamado em `config.toml` e `--tokens-file` seguindo symlinks de propósito (documentado para dotfiles). |
| **AUD-10** | **PARCIAL** | Commit `916e0c3`: `engine/cmake/strata_optmus.cmake:151-171` agora instala todos os `notices/*.txt` (`P100-STRATA-SPECIAL-KERNELS`, `QR0N-P100-STRATA`, `DFLASH2-TJM8874`, `INKLING-2-MINI-DFLASH2`, `QWEN4-35B-A3B`) e `engine/third_party/zstd-dec/LICENSE` como `ZSTD-DEC-BSD-3-CLAUSE.txt`. `test_pkgbuild.py` verifica isso. | Como `PKGBUILD` compila com `STRATA_BUILD_TESTS=ON`, o binário `strata` linka `ggml/src/libggml-cpu.a` e `ggml/src/libggml-base.a`, mas `engine/third_party/strata-ggml/LICENSE` não é instalado no pacote. A procedência dos notices herdados do upstream e a decisão sobre os arquivos grandes (`docs/bench-results`, `docs/media/pagoda-preview.webp`) seguem pendentes de conferência — **não se declara conformidade jurídica completa**. |
| **AUD-11** | **CONFIRMADO** *(build `sm_60`/script; runtime e CI remoto manual: **NÃO VALIDÁVEL NESTE AMBIENTE**)* | Commit `ecbb15c`: `engine/cmake/backends/cuda.cmake:38-46, 94-103` desativa `STRATA_CUBLASLT_MXFP8` quando todas as arquiteturas são `< sm_75`. Confirmado em `engine/build/p100-sm60/build.ninja`: **0 ocorrências** de `STRATA_CUBLASLT_MXFP8` e **63 imagens ELF `sm_60`**. `.github/scripts/cuda12_sm60_compile.sh` valida major `14` no `g++-14`; `.github/workflows/optmus-ci.yml` adiciona `Acquire::Retries=5`. | **`libcublasLt.so.12` continua em `NEEDED`** do binário `strata` por duas razões confirmadas: (1) o alvo `CUDA::cublas` do CMake puxa `/opt/cuda-12.8/lib64/libcublasLt.so` diretamente em `LINK_LIBRARIES` e (2) `readelf -d /opt/cuda-12.8/lib64/libcublas.so.12` mostra `NEEDED: [libcublasLt.so.12]` (dependência transitiva do cuBLAS 12.8). O job manual no GitHub Actions continua `skipped` e não há execução em GPU. |

---

## 4. Novos achados (ordenados por gravidade)

### `NEW-01` — `--logits-format q36` na matriz de paridade envia flags rejeitadas pelo motor `q36_engine.cu`
- **Gravidade:** Alta
- **Arquivo:** `tools/p100_parity_matrix.py` e `engine/src/qwen35/q36_engine.cu`
- **Localização:** `tools/p100_parity_matrix.py:424-440, 475-483`; `engine/src/qwen35/q36_engine.cu:5348-5418, 5614`
- **Condição:** Executar `p100_parity_matrix.py --logits-format q36 --dump-logits` (ou sem `--dump-logits`) contra um motor `q36_engine.cu` real (fora de `--serve`).
- **Impacto:** `build_cmd()` sempre inclui `--deterministic` e `--stats`. Em `q36_engine.cu:5348-5418`, essas duas flags **não existem** fora de `--serve` e encerram o processo com código `2` (`usage: strata-q36 ...`). O fallback de `tools/p100_parity_matrix.py:475-483` acha que a culpa foi da flag de logits, remove `--dump-full-logits`, reexecuta com `--deterministic` e `--stats` e **falha de novo**, pulando toda a matriz (`SKIP`). Além disso, em `q36_engine.cu:5614`, `--dump-full-logits` força o caminho sem MTP (`if (E.mtp_d > 0 && forced.empty() && !ff)`), o que muda o caminho de execução medido quando MTP está habilitado.
- **Reprodução ou argumento:** **Reproduzido ao vivo** em `/tmp` com stub espelhando exatamente o parser de `q36_engine.cu:5348-5418`: `baseline` saiu com `FAIL`, `logits_unsupported_by_engine: "usage: strata-q36 --model GGUF (rejected: --deterministic)\n"`, e `iq_xmad` foi marcado `SKIP`.
- **Teste sugerido:** Adicionar caso em `test_p100_parity_matrix.py` com um stub que valide estritamente a lista real de flags de `q36_engine.cu` (rejeitando `--deterministic` e `--stats` em `--logits-format q36`).
- **Nível de confiança:** Alta (reproduzido ao vivo e confirmado na leitura direta de `q36_engine.cu`).

### `NEW-02` — Corrida entre `fork()`, `setsid()` e `kill(-pid)` com `waitpid` bloqueante em `launch_managed`
- **Gravidade:** Alta
- **Arquivo:** `engine/src/optmus_cli/process_mgr.cpp`
- **Localização:** `engine/src/optmus_cli/process_mgr.cpp:391, 423, 443-446`
- **Condição:** Após `fork()` em background, `read_proc_starttime(pid)` falhar (`linha 421`) ou `write_private_file_atomic(xdg.state_file, ...)` falhar (`linha 442`) antes que o processo filho tenha conseguido executar `setsid()` (`linha 391`).
- **Impacto:** O pai assume `pgid = pid` e chama `::kill(-pid, SIGKILL)` (ou `SIGTERM`). Enquanto o filho ainda não completou `setsid()`, o grupo `-pid` não existe (`ESRCH`) — o sinal não atinge o filho! Em seguida, `::waitpid(pid, &wst, 0)` fica **bloqueado indefinidamente** esperando um filho que pode rodar por horas (e manter a VRAM alocada), especialmente no caminho de `SIGTERM` se o erro for de disco cheio/permissão ao gravar `instance.json`.
- **Reprodução ou argumento:** **Inferido por leitura de código** (não há sincronização via pipe entre filho pós-`setsid()` e pai antes de sinalizar `-pid`).
- **Teste sugerido:** Sincronizar pai e filho com um `pipe` (`O_CLOEXEC`): o filho fecha/escreve após `setsid()` antes de `execvp`, ou o pai sinaliza `pid` (não `-pid`) até confirmar que o grupo existe (`::getpgid(pid) == pid`); usar `waitpid` com prazo curto + fallback `SIGKILL` ao `pid`.
- **Nível de confiança:** Alta (falha estrutural clara de concorrência POSIX).

### `NEW-03` — Cobertura de apenas 1 janela (`STRATA_DUMP_FIRST_LOGITS`) aparece como `Logits: VERIFIED` sem limitação
- **Gravidade:** Média
- **Arquivo:** `tools/p100_parity_matrix.py`
- **Localização:** `tools/p100_parity_matrix.py:336-338, 550-564, 624-630`
- **Condição:** Um *native pack* deixa `--dump-logits` vazio (0 bytes) e escreve apenas a linha única de `STRATA_DUMP_FIRST_LOGITS` (`kind == "first"`, 1 janela de verificação).
- **Impacto:** O relatório JSON retorna `"logits_verified": true` e `"logits_limitations": []`, e o Markdown imprime `Logits: **VERIFIED** (1 case(s) compared, format generate)` — **sem informar** que apenas a primeira janela foi comparada, não todos os tokens gerados. Isso contradiz a promessa de `CLAUDE_POST_ANTIGRAVITY_FIXES.md:51` ("está dito no relatório").
- **Reprodução ou argumento:** **Reproduzido ao vivo** em `/tmp` com stub gravando 0 bytes em `--dump-logits` e 3 floats em `STRATA_DUMP_FIRST_LOGITS`: saída retornou `"logits_format": "generate"`, `"logits_verified": true`, `"logits_limitations": []` e `- Logits: **VERIFIED** (1 case(s) compared, format \`generate\`)`.
- **Teste sugerido:** Em `test_p100_parity_matrix.py` (modo `native`), exigir que `logits_limitations` e o cabeçalho Markdown digam explicitamente que a comparação cobriu apenas 1 janela (`first`, 1 linha) e reportem o formato real observado (`first` vs `dump`) em `logits_format`.
- **Nível de confiança:** Alta (reproduzido ao vivo).

### `NEW-04` — `--require-logits` é ignorado sem `--dump-logits` e não impede execução dos casos seguintes após falha do baseline
- **Gravidade:** Média
- **Arquivo:** `tools/p100_parity_matrix.py`
- **Localização:** `tools/p100_parity_matrix.py:567-575, 615-620`
- **Condição:** (a) Passar `--require-logits` sem `--dump-logits`; (b) passar `--dump-logits --require-logits` contra um motor que não produz logits.
- **Impacto:** No caso (a), a ferramenta executa tudo e sai com `"ok": true` e `"logits_requested": false, "logits_verified": false` sem erro nem aviso. No caso (b), `baseline_tokens` é preenchido na linha `569` **antes** da checagem de `--require-logits` na linha `615`, então o baseline falha, **mas os casos seguintes (`iq_xmad`, `iq_hfma2`, ...) continuam sendo executados** (gastando tempo e GPU à toa) e todos falham individualmente em vez de `SKIP`.
- **Reprodução ou argumento:** **Reproduzido ao vivo** em `/tmp`: (a) `--require-logits` sem `--dump-logits` retornou `"ok": true`; (b) com `--dump-logits --require-logits` e 2 candidatos, `calls2_count=3` (todos os 3 executaram e todos saíram `FAIL`).
- **Teste sugerido:** Rejeitar `--require-logits` sem `--dump-logits` com exit `2` (ou implicar `--dump-logits`), e checar `--require-logits` do baseline antes de definir `baseline_tokens`. Adicionar asserções em `test_p100_parity_matrix.py`.
- **Nível de confiança:** Alta (reproduzido ao vivo).

### `NEW-05` — `effective_config` do benchmark ignora sobrescritas após `--` e `has_flag` não trata `--flag=valor`
- **Gravidade:** Média
- **Arquivo:** `engine/src/optmus_cli/commands.cpp`
- **Localização:** `engine/src/optmus_cli/commands.cpp:1531-1540, 1820-1830`
- **Condição:** Rodar `strata-optmus benchmark -- --vram-reserve-mib 7` (ou `--vram-reserve-mib=7`) quando `config.toml` define `hardware.vram_reserve_mib = 1234`, ou rodar `--suite nemochonk`/`cpu`.
- **Impacto:** No JSON, `argv` recebe `--vram-reserve-mib 7`, mas `effective_config.vram_reserve_mib` continua reportando `1234` (valor antigo do `config.toml`). Se o usuário passar `--vram-reserve-mib=7`, `has_flag("--vram-reserve-mib")` não encontra a flag e **envia ambos** (`--vram-reserve-mib 1234` e `--vram-reserve-mib=7`). Em `--suite nemochonk` e `--suite cpu`, `effective_config` exibe `expert_cache`, `ram_keep_gib` e `resident_budget_gib` mesmo sem passá-los.
- **Reprodução ou argumento:** **Reproduzido ao vivo** em `/tmp`: com `hardware.vram_reserve_mib = 1234` no config e `-- --vram-reserve-mib 7`, o JSON imprimiu `"effective_config":{...,"vram_reserve_mib":1234,...}` enquanto `argv` continha `"--vram-reserve-mib","7"`.
- **Teste sugerido:** Parsear sobrescritas (`--flag val` e `--flag=val`) tanto para suprimir o padrão quanto para popular `effective_config` (ou registrar claramente `config_values` vs `overrides`). Cobrir em `test_optmus_benchmark.py`.
- **Nível de confiança:** Alta (reproduzido ao vivo).

### `NEW-06` — `load_instance_state()` ainda segue symlinks em `instance.json`
- **Gravidade:** Média
- **Arquivo:** `engine/src/optmus_cli/process_mgr.cpp`
- **Localização:** `engine/src/optmus_cli/process_mgr.cpp:255-262`
- **Condição:** `instance.json` ser substituído por um link simbólico (apontando para outro arquivo JSON ou quebrado).
- **Impacto:** `load_instance_state()` chama `file_exists()` e `read_text_file()` (com `nofollow=false` e `require_own=false`). Em um symlink válido, `status`/`stop`/`launch` leem o arquivo externo e confiam nos dados de PID; em um symlink quebrado, `file_exists()` retorna `false`, tratando como "sem estado". Isso contradiz a nota em `CLAUDE_POST_ANTIGRAVITY_FIXES.md:87` de que o estado não segue symlinks.
- **Reprodução ou argumento:** **Reproduzido ao vivo** em `/tmp`: criado symlink `instance.json -> external_state.json` (com `pid: 9999999`); `strata-optmus status --json` seguiu o link e retornou `"state":"stale","pid":9999999,"detail":"process 9999999 is not running"`.
- **Teste sugerido:** Usar `lstat` + `read_regular_file(path, text, err, max_bytes, /*nofollow=*/true, /*require_own=*/true)` em `load_instance_state()`, recusando symlink válido ou quebrado com `ProcessStateError` (exit 4). Adicionar caso em `test_optmus_security.py`.
- **Nível de confiança:** Alta (reproduzido ao vivo).

### `NEW-07` — Parser `strata-q36` no `bench.cpp` falha com saída MTP e ignora validação de decimais/parenteses
- **Gravidade:** Média
- **Arquivo:** `engine/src/optmus_cli/bench.cpp`
- **Localização:** `engine/src/optmus_cli/bench.cpp:103-109, 288-308`
- **Condição:** Benchmarkar o caminho `strata-q36` com MTP ligado (linha real em `engine/src/qwen35/q36_engine.cu:5633`), ou com múltiplas linhas `strata-q36: prompt ...`, ou valores `nan`/`inf`/negativos em `pms`/`gms`.
- **Impacto:** Com saída MTP (`strata-q36: prompt 4 tokens in 20.0 ms, 4 generated in 80.0 ms (50.0 tok/s), MTP 2 drafts: ...`), `strata-optmus benchmark` descarta a medição como `"status":"no_metrics"`. Além disso, `text.find(tag)` lê só a primeira ocorrência, `std::sscanf` não valida se `pms`/`gms` são finitos e não negativos, e no trailer de TTFT (`bench.cpp:103-109`) falta checar o `)` de fechamento.
- **Reprodução ou argumento:** **Reproduzido ao vivo** em `/tmp` com stub imprimindo a linha exata de `q36_engine.cu:5633` em `stderr`: retornou `"status":"no_metrics"`, `prefill_tps: null`, `decode_tps: null`.
- **Teste sugerido:** Reaproveitar `scan_lines` e `plain_number` também para `strata-q36` (aceitando formato normal e MTP, checando `)` no trailer TTFT), e adicionar testes em `optmus_cli_test.cpp`.
- **Nível de confiança:** Alta (reproduzido ao vivo).

### `NEW-08` — Pequenas bordas de lock, `--dry-run`, `StalePidReused` e modo foreground em `process_mgr.cpp`
- **Gravidade:** Baixa/Média
- **Arquivo:** `engine/src/optmus_cli/process_mgr.cpp`
- **Localização:** `engine/src/optmus_cli/process_mgr.cpp:337, 468, 507, 561`
- **Condição:**
  1. `linha 507`: `stop` testa `file_exists(xdg.state_file)` **antes** de adquirir `StateLock` (se um `launch` concorrente estiver gravando naquele instante, `stop` pode pular o lock; também falha em symlink quebrado).
  2. `linha 561`: quando `orphans < 0`, `stop --dry-run` pula o erro e responde `stale_cleaned` (`Ok`) em vez de avisar recusa.
  3. `linha 337`: se `verify_managed_instance` retornar `StalePidReused`, `launch` ainda testa `group_alive(existing.pgid)` e pode recusar um relançamento legítimo caso o novo processo alheio que reusou o PID também seja líder de grupo.
  4. `linha 468`: modo foreground remove `xdg.state_file` no encerramento sem readquirir `StateLock`.
- **Reprodução ou argumento:** **Inferido por leitura de código**.
- **Teste sugerido:** Sempre adquirir `StateLock` em `stop` não-`dry-run`; tratar `orphans < 0` também no `--dry-run`; só checar `group_alive` em `launch` quando `vs == VerifyStatus::NotRunning` (não em `StalePidReused`); adquirir `StateLock` (e confirmar PID/starttime) antes de remover `instance.json` no foreground.
- **Nível de confiança:** Alta (verificado linha a linha em `process_mgr.cpp`).

### `NEW-09` — Ordem de `prepend_ld` e `ldd` sem `LC_ALL=C` no wrapper + `gcc14` do AUR exigido para CPU-only
- **Gravidade:** Baixa
- **Arquivo:** `packaging/bin/strata-optmus-engine.in` e `packaging/arch/PKGBUILD`
- **Localização:** `packaging/bin/strata-optmus-engine.in:31-38`; `packaging/arch/PKGBUILD:12`
- **Condição:** Sistema com mais de um `/opt/cuda-12.*` instalado, locale não-inglês, ou usuário tentando compilar só a CLI CPU (`STRATA_OPTMUS_CUDA=off`).
- **Impacto:**
  1. `prepend_ld` coloca cada novo diretório no **início** de `LD_LIBRARY_PATH`; ao iterar em `CONFIGURED_CUDA_LIBDIR`, `/opt/cuda-12.8/lib64` e `/opt/cuda-12.*/lib64`, um `/opt/cuda-12.9/lib64` acaba **antes** do `CONFIGURED_CUDA_LIBDIR` (e antes do `LD_LIBRARY_PATH` explícito do usuário).
  2. `ldd` é invocado sem `LC_ALL=C`; embora no `pt_BR.UTF-8` atual a saída ainda contenha `=> not found`, traduzir essa string em outro locale quebraria a detecção do wrapper.
  3. `gcc14` está em `makedepends` global; neste host ele vem de `chaotic-aur` (não dos repositórios oficiais do Arch), exigindo sua instalação mesmo para quem só quer o pacote CPU-only.
- **Reprodução ou argumento:** **Parcialmente verificado**: `pacman -Si gcc14` confirmou repositório `chaotic-aur`; `LC_ALL=pt_BR.UTF-8 ldd` vs `LC_ALL=C ldd` verificado (em `pt_BR` ainda mantém `=> not found`). Ordem do `prepend_ld` confirmada por leitura direta.
- **Teste sugerido:** Usar `append_ld` (ou iterar em ordem inversa respeitando o `LD_LIBRARY_PATH` do usuário primeiro), rodar `LC_ALL=C ldd`, e documentar claramente no `PKGBUILD`/README a origem do `gcc14` (AUR/Chaotic-AUR).
- **Nível de confiança:** Alta.

### `NEW-10` — Handoff `CLAUDE_POST_ANTIGRAVITY_FIXES.md` desatualizado após o push
- **Gravidade:** Baixa
- **Arquivo:** `docs/handoffs/CLAUDE_POST_ANTIGRAVITY_FIXES.md`
- **Localização:** `docs/handoffs/CLAUDE_POST_ANTIGRAVITY_FIXES.md:3, 121, 124`
- **Condição:** Leitura do handoff após `85ec497` já estar publicado em `origin/main`.
- **Impacto:** O texto afirma *"nada foi enviado ao remoto"* e *"`origin/main` ainda está em `cab1eab`"*, mas na realidade `HEAD == origin/main == 85ec4979d74588418a39735f307fbd4f04376774` e o CI `optmus-ci` (run `50793012890`) já passou.
- **Reprodução ou argumento:** **Verificado** via `git ls-remote origin refs/heads/main` e `gh run view 50793012890`.
- **Teste sugerido:** Atualizar o status de push/CI no próximo commit de handoff (esta auditoria não editou o arquivo existente para preservá-lo intacto).
- **Nível de confiança:** Alta.

---

## 5. Testes realizados e não realizados

### 5.1 GitHub Actions no commit exato `85ec4979d74588418a39735f307fbd4f04376774` (run `50793012890`)

| Job | Estado | Observação |
|---|---|---|
| `CLI under AddressSanitizer + UBSan` | **Passou** (1m19s) | Automático |
| `Docs, registers and links (tools/check docs)` | **Passou** (17s) | Automático |
| `CPU CLI, tests & packaging checks` | **Passou** (52s) | Automático |
| `CUDA 12.8 sm_60 full-engine compile (manual, no GPU)` | **Ignorado (`skipped`)** | Disparo manual; não executado |
| `Whole-engine CPU tests under ASan + UBSan (manual)` | **Ignorado (`skipped`)** | Disparo manual; não executado |

*(Aviso informativo do GitHub: `actions/checkout@v4` emite anotação sobre migração de Node.js 20 → 24.)*

### 5.2 Testes executados localmente nesta re-auditoria (todos offline)

| Comando / Verificação | Resultado |
|---|---|
| `ctest --test-dir engine/build/p100-optmus-cpu --output-on-failure -R '^strata_optmus_'` | **8/8 PASS** (47,70 s): `cli`, `e2e`, `benchmark`, `security`, `process`, `pkgbuild`, `parity_matrix`, `parity_matrix_nonumpy` |
| `ctest --test-dir engine/build/p100-optmus-cpu-san --output-on-failure -R '^strata_optmus_'` | **8/8 PASS** (50,94 s) sob ASan+UBSan |
| `python3 tools/check_vendored.py` | **OK** (`strata-ggml` 62, `strata-gguf-py` 116, `stb` 2) |
| `python3 tools/check --only docs` | **7/7 PASS** (17 s) |
| `cuobjdump --list-elf engine/build/p100-sm60/strata` | **63 imagens ELF, todas `sm_60`** |
| `readelf -d` em `strata` e `/opt/cuda-12.8/lib64/libcublas.so.12` | Confirmou `libcublasLt.so.12` em `NEEDED` tanto direto quanto transitivo via cuBLAS |
| `grep STRATA_CUBLASLT_MXFP8 engine/build/p100-sm60/build.ninja` | **0 ocorrências** |
| Inspeção de `engine/build/p100-sm60-portable/build.ninja` | Zero `-march=native`; baseline `-msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2` |
| Simulação do wrapper `strata-optmus-engine` em `/tmp` | Saiu com código `3` e nomeou `libcuda.so.1` |
| Varredura de `STRATA_*` reais com `TOKEN\|KEY\|AUTH\|SECRET\|PASS` | 22 variáveis encontradas; apenas `STRATA_API_KEY` classificada como secreta |
| 6 reproduções direcionadas em `/tmp` (limpas ao sair) | Confirmaram `NEW-01`, `NEW-03`, `NEW-04`, `NEW-05`, `NEW-06`, `NEW-07` |

### 5.3 Testes não realizados (e motivo)

- **Suíte inteira de 264 testes sob ASan+UBSan:** não reexecutada para respeitar o limite do host (16 GB de RAM, ~5,9 GiB disponíveis e 8,8 GiB em swap no início da revisão). *(Os 10 skips registrados no build anterior são de testes que exigem AVX-512, IOPRIO ou regeneração de golden.)*
- **Recompilação CUDA completa e `makepkg -si`/`pacman -U`:** não executadas (restrição de modo somente leitura, proibição de instalar pacotes globalmente e preservação de RAM).
- **Testes em GPU NVIDIA, paridade numérica real, VRAM ou benchmark real:** não executados (sem Tesla P100 e sem modelo GGUF neste ambiente).

---

## 6. Limites da validação sem P100 e sem o modelo real

O que os testes com stubs **comprovam**: lógica de parsing de argumentos, filtros de variáveis, proteção contra symlinks/FIFOs, fluxo de sinais entre processos de teste, validação de cabeçalhos/streaming de dumps binários e códigos de saída da CLI.

O que **só** a Tesla P100 física junto com o modelo real (`Qwen4-35B-A3B-GSQ-RCO ISTA IQ3_XXS`) consegue comprovar:

- Se `strata` (`sm_60`) carrega corretamente `libcuda.so.1`, `libcudart.so.12`, `libcublas.so.12` e `libcublasLt.so.12` com o driver Pascal instalado.
- Se os 63 cubins `sm_60` executam sem erro de kernel, sem overflow/drift numérico em FP16/HFMA2 e sem regressão após remover `STRATA_CUBLASLT_MXFP8`.
- Se `STRATA_DUMP_FIRST_LOGITS` realmente grava uma linha válida no caminho nativo da P100.
- Qual é a tolerância adequada (`--logit-tol`), calibrada a partir de `baseline_repeat` na placa real.
- Se as flags de memória (`--vram-reserve-mib`, `--ram-keep-gib`, `--resident-budget-gib`, `--expert-cache`) funcionam bem e evitam OOM em 16 GB VRAM + 16 GB DDR4 (especialmente em 64K–256K).
- Velocidades reais (tok/s) e comportamento de streaming NVMe.

---

## 7. Próximos passos

### Dá para fazer agora (sem P100)

1. Corrigir **`NEW-01`** (`--logits-format q36` não enviar `--deterministic`/`--stats`; documentar desativação do MTP com `--dump-full-logits`) com stub estrito.
2. Corrigir **`NEW-02`** (sincronizar `setsid()` via pipe antes de `kill(-pid)` em `launch_managed` e evitar `waitpid` infinito).
3. Corrigir **`NEW-03`** e **`NEW-04`** em `tools/p100_parity_matrix.py` (avisar explicitamente cobertura de 1 janela no relatório; `--require-logits` exigir `--dump-logits` e interromper candidatos se o baseline falhar).
4. Corrigir **`NEW-05`** (`effective_config` refletir sobrescritas após `--`, `has_flag` aceitar `--flag=valor`, mostrar só campos aplicáveis ao `suite`).
5. Corrigir **`NEW-06`** (`load_instance_state()` recusar symlinks válidos ou quebrados usando `lstat` + `O_NOFOLLOW`).
6. Corrigir **`NEW-07`** (parser `strata-q36` no `bench.cpp` aceitar saída MTP, múltiplas linhas e validar decimais; checar `)` no trailer TTFT).
7. Ajustar **`NEW-08`** (lock no `stop`, `dry-run` com `orphans < 0`, `StalePidReused` no `launch`, lock na limpeza foreground) e **`NEW-09`** (ordem do `prepend_ld`, `LC_ALL=C ldd`, nota sobre `gcc14` do AUR).
8. Atualizar **`NEW-10`** (`CLAUDE_POST_ANTIGRAVITY_FIXES.md` refletindo `origin/main` e CI verde).
9. Avaliar inclusão de `engine/third_party/strata-ggml/LICENSE` no pacote instalado (enquanto `strata` linkar `libggml-cpu.a`/`libggml-base.a`) e conferir a procedência dos notices herdados do upstream (`AUD-10`).
10. Se quiser validar o CI manual de compilação CUDA antes da chegada da placa, disparar `CUDA 12.8 sm_60 full-engine compile` no GitHub Actions.

### Só com a P100 e o modelo real

1. Rodar `strata-optmus-engine` contra a Tesla P100 física com `nvidia-utils`/driver Pascal instalado.
2. Executar `tools/p100_parity_matrix.py`: primeiro `baseline_repeat` para medir o piso de não-determinismo, calibrar `--logit-tol`, e depois rodar XMAD vs HFMA2 e demais switches isolados.
3. Confirmar na prática que `STRATA_DUMP_FIRST_LOGITS` grava o arquivo no caminho nativo IQ3_XXS.
4. Medir consumo real de VRAM, RAM RSS, swap e NVMe com `Qwen4-35B-A3B-GSQ-RCO ISTA IQ3_XXS` em contextos crescentes (16K → 32K → 64K → 128K → 256K).
5. Executar benchmarks reproduzíveis reais (`xmad` vs `hfma2` vs baseline) e confirmar ausência de regressão no prefill sem `STRATA_CUBLASLT_MXFP8`.
