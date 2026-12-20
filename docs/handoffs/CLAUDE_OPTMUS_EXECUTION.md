# Execução autônoma P100 Strata Optmus X — handoff

> Documento vivo. **Push feito a pedido do usuário em 20/12/2026**: `origin/main` foi de `8678e40` para `248fff0` (avanço simples, sem force-push, histórico intacto, nenhum arquivo grande removido). O repositório é **público**. Este arquivo foi atualizado depois, em um commit de documentação seguinte.
> **Nenhum resultado aqui é medição em hardware.** O host não tem GPU NVIDIA nem Tesla P100: `nvidia-smi` não existe e o
> `lspci` só mostra uma FirePro W5100 (AMD). Testes com stub provam o encanamento (env, argv, parsing, falhas), não desempenho nem paridade na P100.
> Última atualização: 20/12/2026, depois do push e do CI verde (ver o quadro "Estado atual" e a seção 14).

## Estado atual (leia primeiro)

| Item | Estado |
|---|---|
| Git | `origin/main` em `c0b2960` no último push; 22 commits sobre `8678e40`. Nada local pendente além deste arquivo. Repositório **público**. |
| Etapas 0–9 | Feitas e commitadas, com as ressalvas abaixo. Etapa 10 (agentes): Codex usado com sucesso, OpenCode indisponível, OMP não usado (seção 13). |
| Testes locais (todos reais, sem GPU) | CPU `ctest --preset p100-optmus-cpu` 6/6; sanitizado completo 262/262 (252 + 10 skipped); CLI sob ASan+UBSan 6/6; CUDA `p100-sm60` host-only 8/8; `makepkg` CPU-only exit 0 + `check()` 6/6 + `namcap` 0 erros. |
| Compilação CUDA 12.8 sm_60 | Feita localmente (213 passos, 63 ELF `sm_60`), **sem executar em GPU**. No CI ainda não rodou (job manual). |
| CI real (GitHub Actions, runner Ubuntu) | **Verde nos 3 jobs automáticos**, em `e289d8f` e em `c0b2960`: docs, CPU CLI+testes+empacotamento, CLI sob ASan+UBSan. Os 2 jobs manuais (CUDA e sanitizers completos) **não rodaram** (`skipped`). Detalhes na seção 14. |
| Bloqueado por hardware | Tudo que exige a P100 física (seção 12, item 6). |
| Decisões do usuário pendentes | Licença do Special e arquivos grandes de `docs/` antes de divulgar; `-march=native` no pacote; dependências de runtime do pacote CUDA. |

## 1. Estado do git

- Repositório local: `/home/wesio/src/p100-research/p100-strata-optmus-X`, branch `main`. Remoto: `wesiofilhoIF/p100-strata-optmus-X`.
- **Commit inicial:** `8678e400497f4171b039697160bafc6c49736f00` (= `origin/main`, árvore limpa no início, baseline `ctest -R optmus` 4/4).
- **Commits desta execução (20 no push `8678e40..248fff0`, mais o commit de documentação que atualizou este arquivo; a lista abaixo é a de código/CI, os `docs(handoff)` intermediários não são listados):**

| Commit | Mensagem | Etapa |
|---|---|---|
| `2b214a6` | fix(bench): apply real P100 kernel selection, validate tokens, honor pp/tg/repeats | 2 |
| `90fe092` | fix(cli): repair direct engine launch (--mode engine) | 3 |
| `a770ca6` | fix(parity): compare tokens and logits separately | 4 |
| `b01ffa8` | build(presets): add p100-optmus-cpu-san ASan/UBSan preset | 5 |
| `2ef1c51` | docs: fix the three doc-drift failures found by tools/check docs | 5 |
| `e5af76c` | fix(security): harden sensitive XDG files and keep the API key out of argv | 7 |
| `1c47c5d` | fix(arch): fail early without gcc14 for the CUDA build and fix the cuda optdepend | 7 |
| `8723b5e` | docs(cli): document benchmark/launch semantics, security model and sanitizer preset | 2,3,4,7 |
| `19fdaf6` | docs: consolidate reviews and execution handoff | 12 |
| `0873c76` | ci(sm60): compile the full CUDA 12.8 engine without the -devel container; add sanitizer and docs jobs | 6 |
| `3db1487` | fix(quant): remove undefined behaviour found by the ASan+UBSan CPU run (`x86_dots.inc` + vendored `quants.c`, `UPSTREAM.md` item 4, `conversation_heap_test` ASan quarantine override) | 5 |
| `d042cd4` | docs: mark CPU UBSan cleanup done (262/262 under ASan+UBSan) and split the roadmap item | 5 |
| `7a08f33` | fix(security): keep shell-exported credentials out of runconfig.json; harden log and dir helpers (+ e2e test isolation fix) | 7 |

- Tudo está commitado, exceto atualizações posteriores a este arquivo (rode `git status`).
- Para ver tudo: `git log --oneline 8678e40..HEAD` e `git diff 8678e40..HEAD --stat`.

## 2. ETAPA 1 — Revisões A e B confrontadas com o código

**Revisão A (ChatGPT)** — tratada como hipótese, verificada no código e na história:

| # | Alegação | Veredito |
|---|---|---|
| A1 | `benchmark --kernel` não chega ao subprocesso | **Confirmado** (só ia para o JSON). Corrigido |
| A2 | `--pp` / `--repeats` não controlam o motor | **Confirmado**. Corrigido |
| A3 | benchmark CPU confunde teste unitário com desempenho | **Confirmado** (rodava `strata_optmus_cli_test`). Corrigido |
| A4 | `launch --mode engine` precisa de tokens e a CLI não valida | **Confirmado** (falhava depois, em segundo plano). Corrigido |
| A5 | matriz de paridade compara stdout | **Confirmado**; além disso lia o dump de logits como texto, mas o formato é binário. Corrigido |
| A6 | permissões de config / arquivos sensíveis | **Confirmado**: dirs 0777 sob `umask 0`, log 0644, chave de API no argv e no `runconfig.json`. Corrigido |
| A7 | CI não compila o motor completo para SM 6.0 | **Confirmado**. Job reescrito (ver 6); **ainda não executado em CI** |
| A8 | PKGBUILD não validado no Arch | **Parcial**: `.SRCINFO` conferido em sincronia, `namcap` limpo, bug do `gcc14` corrigido; **build real de pacote ainda pendente** (ver 8) |

**Revisão B (agente Hermes de Paulo):**

| # | Alegação | Veredito |
|---|---|---|
| B1 | roadmap "UBSan cleanup and sanitize snapshot" pendente | **Procede e foi mal formulado**: mistura limpeza de sanitizers com sanitização do snapshot. Ver 5 |
| B2 | workflows antigos removidos sem investigar a causa | **Investigado** (ver 5.3) |
| B3 | compilação CUDA só manual | **Confirmado** e mantido manual de propósito (job longo); ver 6 |
| B4 | paridade não validada em GPU real | **Verdade, e continua**: precisa da P100 física |
| B5 | repositório ~258 MB | **Medido**: 180,1 MB rastreados + 58 MB de `.git` (ver 7) |
| B6 | orçamento de memória do Qwen4-35B ISTA em 16 GB é apertado | **Verdade e não verificado aqui**: ver 9 |

## 3. ETAPAS 2, 3, 4 — Benchmark, launch engine, matriz de paridade (commitadas)

**ETAPA 2 `2b214a6`.** `strata-optmus benchmark` reescrito (`engine/src/optmus_cli/commands.cpp`, novo `bench.cpp/.hpp`, `hardware.cpp` com `run_command_ex`):
- Cada filho parte de um **baseline limpo**: as 18 variáveis P100 (`p100_env_keys()`) são removidas do ambiente e só então `--kernel xmad|hfma2` define `STRATA_IQ_SM60_IMPL`. O kernel efetivo e o ambiente aplicado vão no relatório.
- `--pp CSV` (prompts sintéticos determinísticos), `--tg`, `--repeats 1..100`, `--tokens/--tokens-file`, `--context`, `--kv`, `--timeout`, `--engine-bin`, `--allow-no-gpu`, `--save`, `--dry-run`, `--json`.
- Métricas vêm **só do `--stats` do motor** (tok/s de prefill/decode, TTFT); RSS de pico via `wait4`. **VRAM não é amostrada (`null`).** Execução sem métrica parseável vira `no_metrics`/`failed`/`timeout`, nunca número inventado.
- Sem GPU e sem `--allow-no-gpu`: exit 5. Suite `cpu` exige `--cpu-bench-bin` e recusa `*_test`.
- Testes: `test_bench_helpers` (112 checks) e `test_optmus_benchmark.py` (motor stub que registra env/argv), registrado como `strata_optmus_benchmark_test`.

**ETAPA 3 `90fe092`.** `launch --mode engine` valida antes de iniciar (`validate_engine_token_args` em `engine_resolver.cpp`): exige `--tokens` **ou** `--tokens-file` (exatamente um) salvo `--serve`; `--max-new` positivo; prompt+max_new ≤ contexto; rejeita `--native/--model/--max-context/--kv/--pack/--gpu` repetidos após `--`. Execução única roda em **primeiro plano** (saída e status chegam ao usuário); `--background` mantém o modelo gerenciado. **Modo server inalterado** (não pede tokens; verificado por dry-run). Testes e2e adaptados e novos testes em `test_optmus_benchmark.py`.

**ETAPA 4 `a770ca6`.** `tools/p100_parity_matrix.py` reescrito: tokens (linha `output  :`/`gen:`) comparados **exatamente** com a primeira divergência; logits lidos do formato binário real (`int32 n_vocab, int32 n_rows, float32 rows`) com max|Δ|, linhas com argmax diferente, forma e não-finitos; logs só varridos por NaN/Inf; erros preservam exit/timeout/cauda; perf informativa; caso `baseline_repeat`. **`--logit-tol` padrão 1e-2 é um placeholder NÃO calibrado** (sinalizado no relatório e na doc). Teste offline com stub: `strata_optmus_parity_matrix_test`.

## 4. ETAPA 7 — Segurança (commit `e5af76c`) e PKGBUILD (`1c47c5d`)

Implementado em `xdg_paths.cpp/.hpp`, `process_mgr.cpp`, `commands.cpp`, `engine_resolver.cpp`, `config.cpp`:
- `write_file_atomic`: arquivo temporário `O_EXCL|O_NOFOLLOW`, modo exato (0600 por padrão, independe do `umask`), `fsync` do arquivo e do diretório, **recusa symlink/arquivo não regular no destino**, nunca escreve por um symlink temporário plantado.
- `ensure_dir` cria 0700; `ensure_private_dir` exige dono == euid e remove bits de grupo/outros (aceita symlink para diretório próprio). Config/state/logs/cache usam isso; `setup` aperta diretórios antigos.
- `config.toml`, `runconfig.json`, `instance.json`, arquivo de prompts do benchmark e o log do motor: **0600**; log aberto com `O_NOFOLLOW` e log 0644 antigo é apertado; `logs --clear` recusa log symlink.
- **Chave de API**: vai ao servidor por `STRATA_API_KEY` (env), **não** mais por `--api-key` no argv (visível em `ps`), e **não** é gravada no `runconfig.json`. `launch --dry-run`, `launch --json`, `config show` (texto e JSON) mascaram como `<redacted>`; `config get server.api_key` ainda devolve (pedido explícito).
- `doctor` ganhou o check `private_files` (warn se arquivos sensíveis estiverem legíveis por outros).
- Testes: 29 checks C++ novos (141 no total) e `strata_optmus_security_test` (servidor stub grava argv/env; modos sob `umask 0`; recusas de symlink). **Teste de mutação**: contra o binário anterior (`build/p100-optmus-cpu`, ainda sem o endurecimento) o teste novo reprova já no 1º assert (`strata-optmus is 0700 (got 0o777)`), então não é vacuoso.
- Validação de processo (PID + starttime + assinatura de cmdline) **já estava correta** e coberta por e2e; nada alterado.
- **Achado da revisão independente do Codex (`7a08f33`) — vazamento que meus testes não pegaram:** `build_launch_spec` copiava **todo** `STRATA_*` do ambiente do chamador para `runconfig.json`; uma `STRATA_API_KEY` exportada no shell era gravada (0600, mas persistida). Confirmado no código e corrigido: `is_secret_name` (API_KEY/TOKEN/SECRET/PASSWORD) é compartilhada e nomes secretos não entram no mapa gravado (o filho continua herdando o ambiente, comportamento inalterado). Teste de regressão `5b` em `test_optmus_security.py`; **falhou contra o binário anterior à correção e passa com ela** (teste de mutação real). Outros pontos do Codex tratados no mesmo commit: `ensure_dir` restaura 0700 sob `umask 0777`; `open_private_append` recusa log de outro dono, sem `fstat` ou que não possa ser restringido a 0600. Pontos **documentados, não alterados** (decisão deliberada, ver "Security model"): TOCTOU entre checagem e escrita só é explorável pelo mesmo usuário (diretórios 0700 do próprio dono); config symlinkada não é escrita; sem `chmod` em alguns FS a criação falha com erro claro. O Codex fez revisão **estática**; não rodou os testes.
- **Limite conhecido**: `launch --api-key KEY` ainda expõe a chave no argv **da própria CLI** durante o comando. Preferir `strata-optmus config set server.api_key ...`. Documentado em `docs/CLI-OPTMUS.md`.

**PKGBUILD (`1c47c5d`)**: `nvcc` 12.8 com o `g++` padrão (GCC 16) falha com rc=1 (testado aqui). Antes o PKGBUILD só passava `g++-14` se existisse e seguia no meio da compilação; agora `STRATA_OPTMUS_CUDA=on` aborta cedo e `auto` cai para CPU-only com aviso. `optdepends` do `cuda` corrigido (o `cuda` do repositório Arch é 13.x e não gera sm_60; precisa CUDA 12.x em `/opt/cuda-12.x`). `.SRCINFO` regenerado e conferido com `makepkg --printsrcinfo`; `namcap PKGBUILD` limpo.
**Achados de empacotamento ainda NÃO tratados:** (a) o `ggml-cpu` é configurado com `-march=native` (`GGML_NATIVE:BOOL=ON` no cache do build CUDA): o binário do pacote é específico da CPU de quem compilou; (b) o `strata` CUDA linka dinamicamente `libcuda.so`, `libcublas.so`, `libcublasLt.so` e `libcudart` (verificado em `build.ninja`), então o runtime exige driver NVIDIA e cuBLAS 12 (o wrapper `strata-optmus-engine` já antepõe `/opt/cuda-12.8/lib64`); (c) `pkgver` fixo `0.1.0.r2.gcffc15c` é só placeholder de pacote `-git`.

## 5. ETAPA 5 — UBSan, sanitizers e workflows antigos

### 5.1 Infraestrutura (commit `b01ffa8`)
Presets `p100-optmus-cpu-san` (configure/build/test): `-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer`, `RelWithDebInfo`, `ASAN_OPTIONS=detect_leaks=1:...`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`. Antes não havia **nenhuma** opção de sanitizer na árvore CMake e o preset CPU só compilava os 5 alvos `strata_optmus_*`: os outros ~256 testes registrados nunca tinham sido compilados, então "testes CPU passam" só dizia respeito aos testes do Optmus.

### 5.2 Resultado do ctest sanitizado completo (preset `p100-optmus-cpu-san`, GCC 16, 262 testes)
Build: 615 passos, 0 erros de compilação (a única falha de link no meio foi por eu ter editado fontes durante a build; refeito). **Resultado final: 262 testes = 246 Passed, 10 Skipped, 6 FAILED (942 s; ctest exit 8)** (log: `/tmp/claude-1000/s/714267945932/scratchpad/san_ctest.log`, pode ser apagado por reboot; reexecute com `ctest --preset p100-optmus-cpu-san`).
Os 5 testes `strata_optmus_*` + `strata_optmus_security_test` **passam sob ASan+UBSan**; os 141 checks do `strata_optmus_cli_test` também.

**Falhas do 1º run (6) e o que foi feito, commit `fix(quant)` (hash em `git log`):**

| Teste | Achado | Onde | Resolução |
|---|---|---|---|
| `iq_avx2_parity`, `iq_avx2_parity_iq3s_mt1`, `iq_avx1_parity` | `left shift of 63649 by 16 places cannot be represented in type 'int'` (`uint16_t` promovido a `int`) | `third_party/strata-ggml/.../x86/quants.c:3452,3457,3544,3553` e o port `src/quant/x86/x86_dots.inc:2831,2836,2923,2932` | **Corrigido**: `(uint32_t) signs[k] << 16`, o mesmo cast que o arquivo já usava nos outros sítios |
| `quant_selftest` | `load of misaligned address ... 'const uint32_t'` | `src/quant/x86/x86_dots.inc:1050` (`aux = (const uint32_t *)x[i].scales`) | **Corrigido**: cópia `memcpy` para `uint32_t aux_buf[3]` (blocos de 110 bytes: só 2 bytes de alinhamento nos blocos ímpares) |
| `quant_parity` | misaligned load `const uint32_t` | `quants.c:3621,3622,3760,3762` e `x86_dots.inc:1770,1771,1904,1906` (`*(const uint32_t *)qs`) | **Corrigido**: `STRATA_LD_U32` (memcpy) |
| `conversation_heap_test` | `evicted conversation's RAM stayed with the process (260 of 512 MiB returned)` | teste de RSS | **Não era bug**: a quarentena de 256 MB do ASan segura os blocos liberados. **Provado**: com `ASAN_OPTIONS=quarantine_size_mb=0` o mesmo binário imprime `ok`. Override aplicado só a esse teste (`set_tests_properties ... ENVIRONMENT` em `engine/CMakeLists.txt`); os demais testes mantêm a quarentena |

- Como o UBSan aborta no primeiro achado de cada teste, todos os sítios com o mesmo padrão foram corrigidos de uma vez. Nenhum resultado numérico muda (casts e `memcpy`); isso foi verificado pelos próprios testes de paridade, que agora passam sob ASan+UBSan: `iq_avx2_parity`, `iq_avx2_parity_iq3s_mt1`, `iq_avx1_parity`, `quant_selftest`, `quant_parity` (5/5) e `conversation_heap_test` via `ctest --preset` (1/1).
- **O `quants.c` vendorizado agora é arquivo `edited`**: linha do manifesto atualizada com o novo sha256 e item 4 em `engine/third_party/strata-ggml/UPSTREAM.md`; `python3 tools/check_vendored.py` passa (62 arquivos, 3 `edited`). O mesmo defeito existe no llama.cpp do pin. **Se alguém atualizar o pin, reaplicar ou descartar essa edição.**
- **Re-execução final (concluída): `ctest --preset p100-optmus-cpu-san` = 100% passou, 262/262 (252 executados + 10 skipped por falta de hardware), 940 s, exit 0**, depois do rebuild completo (`ninja -j2`, exit 0) com as correções. Isso cobre só os componentes CPU; nada de GPU foi sanitizado.
- O item do roadmap do README foi **dividido e atualizado** (UBSan CPU: concluído, com a ressalva de GPU não coberta; varredura do snapshot: HEAD limpo, histórico git não varrido) e ganhou um item pendente sobre licença/arquivos grandes antes de publicar.

Skipped (pré-existentes por falta de hardware/insumos, ex.: `kq512_parity` sem AVX-512; 10 no total): `io_priority_test`, `kq512_parity`, `quant_golden_regen`, `expert_multi_test`, `native_hadamard_test`, `tq_cpu_parity`, `tq_cpu_parity_avx2`, `expert_parity`, `pool_test`, `act_avx512_verify`.

### 5.3 Workflows antigos (investigação, `gh` somente leitura, runs de `cffc15c`)
Removidos em `f8048ea` (substituídos por `optmus-ci.yml`). Resultado dos runs antigos: *Backend compile checks*, *Config snapshot*, *Checks*, *Docs* falharam; *Minimal serving runtime* e *Portable monitor client* passaram. No Linux:
- **py-tools**: 2934 passed / 3 failed — `test_bench_results_index`, `test_check_links`, `test_settings_register`. **Eram 3 drifts de documentação reais** do snapshot e foram **corrigidos** (`2ef1c51`): 44 entradas `STRATA_*`/`NC_*` ausentes em `terminal/data/settings-register.json` (enxertadas, não regeneradas, pois `--no-git` apaga campos de histórico), índice de bench-results desatualizado, link morto em `docs/DOCKER.md`. `tools/check --only docs` passa 7/7 localmente e também num clone raso de 1 commit (17 s).
- **py-tests**: 6982 passed / **5 failed** — 4 dependem do `README.md` raiz do upstream (agora é o README do projeto; o do upstream está em `UPSTREAM_README.md`): `test_inkling_lineup::Credits::test_the_docs_list_the_five_builds_and_the_gsq_credit`, `test_install_scripts_env::Text::test_the_readme_one_liner_cannot_succeed_on_a_failed_download`, `test_net_install_sh::DocumentedLines::test_the_readme_lines`, `test_tui2_023_versions::VersionBump::test_the_documents_that_state_the_current_version_agree`; o 5º, `test_nemochonk_packaging::Plan::test_metal_is_the_clang_script_and_packages_the_kernel_sources`, falha porque `engine/src/nemochonk/pack/metal/build_mac.sh` não está no snapshot. **Reproduzidos localmente** (`/opt/anaconda/bin/python3 -m pytest` em `terminal/`). **Não foram "consertados"** (testam conteúdo do README upstream) e **não foram migrados** para o CI (44 min).
- **Backend compile checks**: CUDA 12.9 e HIP falharam com `failed to register layer ... no space left on device` ao puxar as imagens `-devel` (disco do runner), **não por erro de código**; CUDA 13.0 e SYCL passaram; Metal falhou num link arm64 (não analisado).
- Windows/macOS: não analisados (fora de escopo).
- Migrado para o CI novo apenas o que é leve e reproduzível: job `docs` (`python3 tools/check --only docs`). Workflows upstream completos **não** foram restaurados. O histórico continua recuperável em `cffc15c`.

### 5.4 Metade "sanitizar o snapshot" (segredos/dados pessoais)
Varredura de `git grep` nos arquivos rastreados: **nenhuma string em formato de token** (ghp_/github_pat_/sk-/hf_/AKIA/AIza/xox/chaves privadas/JWT); único arquivo sensível por nome é `tools/docker/compose/.env.example` (só comentários); atribuições literais de credencial são fixtures de teste obviamente falsos; nomes pessoais só na linha `Maintainer`/URL do PKGBUILD (identidade pública do dono); IPs de LAN são placeholders de UI do upstream. Não foi feita varredura do histórico git além do que `git grep` cobre no HEAD.

## 6. ETAPA 6 — CUDA / CMake / CI

**Feito (commit `0873c76`):**
- `.github/workflows/optmus-ci.yml` reescrito: jobs `cli-and-tests` (CPU, `ctest --preset`), **`sanitizers-cli`** (CLI + testes Optmus sob ASan+UBSan, leve), **`docs`** (`tools/check --only docs`), **`cuda12-sm60-compile`** (manual), **`cpu-sanitizers-full`** (manual), `concurrency` com cancelamento.
- Causa do falho antigo atacada: o job CUDA não usa mais `container:`. Libera disco (dotnet/android/ghc/CodeQL), faz `docker pull nvidia/cuda:12.8.1-devel-ubuntu24.04` (tag confirmada existente, 4,7 GB comprimida) e roda `docker run` executando `.github/scripts/cuda12_sm60_compile.sh`, com ccache em `actions/cache`.
- O script usa o **preset real `p100-sm60`** (com `-DCMAKE_CUDA_COMPILER`/`CUDAToolkit_ROOT` sobrescrevendo o `/opt/cuda-12.8` do preset), compila `strata` + `strata-optmus` + `strata-gguf` (213 passos de ninja; `all` tem 1060), mais `strata_optmus_cli_test`, `ksigns_lut_sm60_test`, `h2_expert_layout_test`; **verifica com `cuobjdump --list-elf` que há imagem `sm_60` no binário**; roda `strata-optmus version --json` e o ctest host-only.
- Evidência de configuração (real, local): `cmake --preset p100-sm60` **configurou com sucesso** em 2,8 s ("CUDA enabled, arch 60", "strata-optmus CLI: ON (backend=cuda-sm60, geometry=q4_lite)"). Descoberta: o `strata` linka `cudart_static`, `cudadevrt`, `libcublas`, `libcublasLt` e `libcuda` (stub).

**Compilação CUDA real — CONCLUÍDA (20/12/2026, host sem GPU, nvcc 12.8.61 + g++-14, `/opt/cuda-12.8`, `JOBS=6`, ccache):**
`CUDA_ROOT=/opt/cuda-12.8 JOBS=6 USE_CCACHE=1 .github/scripts/cuda12_sm60_compile.sh` compilou e linkou os **213 passos** (`strata`, `strata-optmus`, `strata-gguf`) sem erro de compilação. Evidência impressa pelo próprio script e conferida por mim depois:
- `cuobjdump --list-elf build/p100-sm60/strata` → **63 imagens ELF `sm_60`**, nenhuma outra arquitetura. O binário `strata` tem ~141 MB.
- `strata-optmus version --json` → `"backend":"cuda-sm60","geometry":"q4_lite"`.
- `ldd strata`: `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12` (dinâmicos, de `/opt/cuda-12.8/lib64`) e `libcuda.so.1 => not found` (esperado aqui: **não há driver NVIDIA neste host**). O **CLI não linka CUDA** (0 libs CUDA). Conclusão para o pacote: o runtime exige o driver NVIDIA (para `libcuda`) e o cuBLAS 12 (pacote `cuda`/`cublas` 12.x); isso precisa constar nas dependências do PKGBUILD CUDA (verificar).
- Testes host-only na árvore CUDA: ksigns_lut_sm60_test, h2_expert_layout_test e os 6 `strata_optmus_*` → **8/8 passaram**, mas só depois de duas correções (o 1º run deu 6/8, script saiu com 8): (a) `strata_optmus_e2e_test` assumia que não existe `strata` ao lado do CLI (na árvore CUDA existe, e o resolvedor o acha de propósito): corrigido rodando uma cópia do CLI de um diretório vazio; (b) `strata_optmus_security_test` falhou no caso novo de credencial herdada do shell porque o binário foi compilado antes da correção — o que também serviu de **teste de mutação** (ver 4).
- **Não é prova de funcionamento**: nada foi executado em GPU. Compilar para `sm_60` não valida correção numérica, desempenho nem a escolha de kernel em P100. As ~850 etapas restantes de `all` (testes GPU) não foram compiladas.
- Pressão de memória: com 15,8 GB de RAM o swap chegou a ~14,4/16,4 GB durante os `.cu` grandes do `qwen35` (`q36_engine.cu`), mesmo com `-j6`. Não aumentar o paralelismo neste host.
- Achado de empacotamento (**novo**): na árvore CUDA, `ggml-cpu` é compilado e linkado no `strata` com **`-march=native`** (15 compilações; `GGML_NATIVE=ON`, inclui AMX/AVX-512). O PKGBUILD compila na máquina do usuário, então o binário é nativo dela e funciona; mas um pacote construído numa CPU e instalado noutra mais antiga pode dar **SIGILL**. Decisão pendente (não alterada, sem testar efeito em desempenho): `-DGGML_NATIVE=OFF` para pacotes redistribuíveis ou documentar que o pacote só vale para a CPU de build. A correção anterior desta nota ("o release não compila o ggml-cpu vendorizado") vale só para a configuração CPU do CLI, não para o alvo `strata` CUDA.

**NÃO feito / NÃO validado:**
- O job `cuda12-sm60-compile` **nunca rodou em CI** (é manual: *Actions → optmus-ci → Run workflow*). Nomes de pacote apt (`g++-14`, `gcc-14`, `ccache`) no Ubuntu 24.04 da imagem **não foram verificados** por mim; o job anterior tinha a mesma suposição.
- Ainda não compilados sob sm_60: os ~850 passos restantes de `all` (testes GPU etc.).

## 7. ETAPA 8 — Tamanho do repositório (somente leitura; nada removido)
Rastreado: 9846 arquivos, **180,1 MB**; `.git` 58 MB (pack 55,96 MiB, ~23 commits agora); `build/` (21 MB) e `engine/build/` (agora bem maior, ver abaixo) são ignorados. Os "258 MB" ≈ 180 + 58 + extras. Maiores: `docs/media/pagoda-preview.webp` 9,6 MB (o maior), `docs/bench-results` 39,6 MB (jsonl do upstream), `terminal/data/settings-register.json` 2,3 MB (+0,1 MB após o enxerto), fixtures `engine/tests/data/clean_p2` ~4,4 MB, `engine/src/program/generate.cpp` 2,2 MB. Duplicatas pequenas: `draft_vocab_en.bin` (158 KB ×2), `nc_tekken_unicode.hpp` (66 KB ×2), dois schemas tauri. **Recomendações (não executadas):** reencodar/remover o `pagoda-preview.webp`, arquivar `docs/bench-results`; **não** fatiar árvores HIP/SYCL/Metal/app (quebra a sincronia com o upstream e o `tools/check`). Atenção: `engine/build/p100-optmus-cpu-san` e `engine/build/p100-sm60` ocupam disco local (gitignored); apague com `rm -rf` se precisar de espaço.

## 8. ETAPA 7 (restante) — Pacote Arch: `makepkg` real executado (CPU-only)

**Feito (20/12/2026):** `STRATA_OPTMUS_CUDA=off STRATA_OPTMUS_JOBS=12 makepkg -f --noconfirm --skippgpcheck` numa pasta temporária, com a cópia do PKGBUILD apontando a fonte para o repositório local (`git+file://...#branch=main`; o PKGBUILD commitado continua apontando para o GitHub e **não foi alterado nessa linha**). Sem `-s`: **nada foi instalado e nenhum pacote do sistema foi tocado.** Resultado: **`makepkg` exit 0**, incluindo o `check()` (os 6 testes `strata_optmus_*` passam dentro do makepkg). Pacote: ~2,5 MiB comprimido, ~7,9 MiB instalado.
- Conteúdo: `/usr/bin/strata-optmus`, `/usr/bin/strata-optmus-engine`, `/usr/lib/strata-optmus/strata-gguf`, completions bash/fish, `/usr/share/strata-optmus/` (config de exemplo + `terminal/`), licenças. **Nenhum `/usr/bin/strata`**: não colide com o Strata original (e nenhum pacote instalado possui `/usr/bin/strata` neste host).
- `namcap` no pacote: **0 erros**; 696 avisos, dos quais 683 são "Referenced python module ... is an uninstalled dependency" (heurística sobre `terminal/`, que importa módulos relativos ao próprio diretório; não são dependências faltando) e o resto, dependências opcionais python já listadas em `optdepends`. O CLI linka só `libstdc++`, `libm`, `libgcc_s`, `libc` (nenhuma lib CUDA).
- Dois defeitos reais achados por esse teste e corrigidos (commit `fix(arch): depend on bash...`): `strata-optmus-engine` é bash mas `bash` não estava em `depends`; e as licenças eram instaladas em dois diretórios (`strata-optmus` e `strata-optmus-git`). Pacote reconstruído e conferido: um diretório só, `bash` em `Depends`. `.SRCINFO` regenerado.
- **Não feito:** instalar o pacote (`pacman -U` é mudança global do sistema, não autorizada), rodar o servidor a partir de `/usr/share/strata-optmus` (depende da instalação), e o **pacote com CUDA** (`STRATA_OPTMUS_CUDA=on`): a compilação CUDA foi validada pelo script de CI (seção 6), mas não via `makepkg`. Pendente: declarar `nvidia-utils` (libcuda.so.1) e cuBLAS 12 como dependências de runtime do pacote CUDA, e decidir `-march=native` (seção 6).

## 9. ETAPA 9 — Otimizações P100 preservadas / riscos de memória
- Nenhuma otimização P100 foi removida ou tornada padrão: os 18 switches (`STRATA_IQ_SM60_IMPL`, `..._SMEM_GRID`, `..._SMEM_SIGNS`, `P100_PREFILL_FAST`, `PF_H2_SM60`, `HGEMM_SM60`, `ATTN_SM60_HFMA2`, `SCORES_DX_HFMA2`, `Q8_SM60_HFMA2`, `GR_Q8_SM60=12`, `MTP_HC_Q8`, `MTP_PENALTY`, `MTP_PENALTY_TEMP`, `DF2_HFMA2`, `DF2_HEAD_Q4`, `NVFP4_SM60`, `NVFP4_AVX2_PACKED`, `KQ256`) continuam **opt-in**; o baseline do benchmark/paridade os remove do ambiente. Apenas registrados em `settings-register.json` (status `opt-in`, dono `p100-sm60`).
- **Não prometer 256K de contexto com KV Q4 em 16 GB de VRAM**: é alvo de validação, não garantia. O orçamento de memória do Qwen4-35B ISTA na P100 16 GB é apertado e **não foi medido** (sem GPU; o benchmark não amostra VRAM).

## 10. Testes executados (honestamente)
- Árvore normal (`build/p100-optmus-cpu`), **reconstruída com o código final**: `ctest --preset p100-optmus-cpu` → **6/6**; `strata_optmus_cli_test` 144 checks, 0 falhas.
- Árvore CUDA `p100-sm60`: build de 213 passos OK + 8/8 testes host-only (seção 6).
- Árvore sanitizada: suíte completa **262/262** (252 executados + 10 skipped), 940 s, após as correções de UBSan (5.2); depois disso o CLI mudou (item 4) e os 6 `strata_optmus_*` foram reexecutados sob ASan+UBSan: 6/6.
- `tools/check --only docs`: 7/7 (local e clone raso). `makepkg --printsrcinfo` == `.SRCINFO`; `namcap PKGBUILD` sem saída; `bash -n` em PKGBUILD/wrapper/completion/script de CI; YAML do workflow válido (PyYAML; sem `actionlint`/`shellcheck` no host).
- `makepkg` real CPU-only: exit 0 + `check()` 6/6 + `namcap` 0 erros (seção 8).
- **Não executado:** `makepkg` com CUDA, job de CI novo (nenhum), qualquer coisa em GPU, `py-tests` upstream completos (44 min).

## 11. Decisões importantes
- Não regenerar `settings-register.json` com `--no-git` (apaga campos de histórico): enxerto das 44 entradas.
- Não restaurar workflows upstream; migrar só o job `docs`.
- Não "consertar" os 5 testes upstream acoplados ao README; documentados.
- Chave de API por env em vez de argv; `config get` mantém acesso explícito.
- CUDA no CI via `docker run` + disco liberado, não `container:`; manual por duração e custo.
- Vendored ggml: patch mínimo (casts/memcpy) registrado como `edited` no manifesto, em vez de suprimir o achado (suppressions do UBSan não valem com `-fno-sanitize-recover`, e esconderiam novos defeitos).
- `conversation_heap_test` sob ASan: desligar a quarentena só nesse teste (provado artefato), não globalmente.

## 12. Como retomar (ordem sugerida)
1. `git status`; o trabalho já está no `origin/main` (push de 20/12/2026). Novos commits: **não dar push sem decisão do usuário**.
2. UBSan (5.2): **concluído** para CPU (262/262). Só refazer se tocar em código de quantização/CPU (`ctest --preset p100-optmus-cpu-san`, ~16 min).
3. Compilação CUDA: **feita** (seção 6). Repetir só se mudar CUDA/CMake: `CUDA_ROOT=/opt/cuda-12.8 JOBS=6 .github/scripts/cuda12_sm60_compile.sh` (**um build por vez**, `/opt/cuda` é 13.5 e NÃO serve; log em arquivo, monitorar swap).
4. `makepkg` CPU-only e `namcap`: **feitos** (seção 8). Falta o `makepkg` com `STRATA_OPTMUS_CUDA=on` e a decisão do `-march=native`.
5. (feito) árvore normal reconstruída e 6/6.
6. Com a **P100 física**: `tools/p100_parity_matrix.py` (calibrar `--logit-tol` com `baseline_repeat`), `strata-optmus benchmark --suite engine` com repetições, amostragem de VRAM (não existe), validar orçamento de memória do Qwen4-35B ISTA e a viabilidade de contexto longo com KV quantizado.
7. Rodar manualmente no GitHub o job `cuda12-sm60-compile` (e `cpu-sanitizers-full`): *Actions → optmus-ci → Run workflow*. O push já foi feito, então o workflow novo existe no remoto; ele **ainda não rodou em CI** (os jobs automáticos `cli-and-tests`, `sanitizers-cli` e `docs` disparam no push: conferir o resultado deles na aba Actions).

## 13. ETAPA 10 — Agentes externos
- **Codex (`delegate_to_codex`, somente leitura): usado com sucesso** na revisão independente do endurecimento de segurança (seção 4). A 1ª tentativa falhou com `ENOENT` porque `~/.npm-global/bin/codex-acp` ainda não existia (foi criado pelo usuário às 20:06, depois); com o usuário autorizando ("Pode usar Codex-acp") a 2ª tentativa funcionou e achou 1 defeito real (alta severidade) + 4 melhorias, todos verificados por mim no código antes de agir. Sem segredos no prompt.
- **OpenCode (`delegate_to_opencode`)**: falhou com `ENOENT` (`~/.npm-global/bin/opencode` não existe; há `/usr/bin/opencode`, mas o MCP aponta para o caminho acima). **Não usado.**
- **OMP (`delegate_to_omp`)**: não usado (o trabalho foi todo local e dependia de builds e testes que eu mesmo precisava rodar e validar).
- Para uma revisão futura: Codex em `engine/src/optmus_cli/xdg_paths.cpp` e `process_mgr.cpp` de novo depois de qualquer mudança em arquivos sensíveis.

## 14. Pós-push: primeiro CI real (20/12/2026) — resultado final

Pushes feitos a pedido do usuário, todos avanços simples: `8678e40..248fff0` (20 commits), `..e289d8f` e `..c0b2960` (2 commits de documentação). O workflow `optmus-ci` dispara em `push`.

Leitura por `gh` (somente leitura) depois que os runs terminaram:

| Run | Commit | Resultado |
|---|---|---|
| `50695960907` | `c0b2960` | **success** |
| `50695797640` | `e289d8f` | **success** |
| `50695766528` | `248fff0` | cancelled (substituído pelo push seguinte via `concurrency`; não é falha) |
| `50682490868` | `8678e40` (antes desta execução) | success |

Jobs do run `c0b2960` (todos `success`):
- **CPU CLI, tests & packaging checks** (52 s): configure, build, `ctest` do Optmus **6/6** (cli, e2e, benchmark, pkgbuild, security, parity_matrix), "Verify CLI does not link CUDA runtime" (o `ldd` do CLI mostra só `libstdc++`, `libm`, `libgcc_s`, `libc`) e checagens de sintaxe de shell.
- **CLI under AddressSanitizer + UBSan** (47 s): build do CLI e dos testes com ASan+UBSan e **6/6** passando sob sanitizers (conferi no log que os testes de fato executaram, não só o build).
- **Docs, registers and links** (17 s): `tools/check docs`.
- `Whole-engine CPU tests under ASan + UBSan (manual)` e `CUDA 12.8 sm_60 full-engine compile (manual, no GPU)`: **skipped**.

O que isso prova e o que não prova:
- Prova que o CLI, seus testes e a checagem de docs funcionam num runner limpo (Ubuntu, GCC do runner), não só neste host (CachyOS, GCC 16), e que o job novo de sanitizers é executável em CI.
- **Não prova** a compilação CUDA em CI (o job é manual e nunca rodou; a compilação CUDA 12.8 foi feita só localmente), nem a suíte sanitizada do motor inteiro em CI (262 testes, ~16 min, também manual), nem nada em GPU.

Próximos passos sem P100: disparar manualmente `cuda12-sm60-compile` e `cpu-sanitizers-full` (*Actions → optmus-ci → Run workflow*; os nomes dos pacotes apt do job CUDA continuam sem verificação); `makepkg` com `STRATA_OPTMUS_CUDA=on`; decidir `-march=native`; declarar `nvidia-utils`/cuBLAS 12 no PKGBUILD CUDA; revisão Codex dos arquivos sensíveis após qualquer mudança neles.
