# Handoff — Auditoria Técnica Independente (Antigravity) — P100 Strata Optmus X

## Metadados do Handoff

- **Origem:** Antigravity (auditoria técnica independente, estritamente somente leitura)
- **Destinatário:** próximo agente / mantenedor responsável pelas correções pré-P100
- **Repositório:** `https://github.com/wesiofilhoIF/p100-strata-optmus-X`
- **Commit auditado:** `4fd725ce9aacc2ed887a025966edca7ddb6c6b70` (`main` == `origin/main`, diff sobre `8678e40`)
- **Handoff anterior revisado:** `docs/handoffs/CLAUDE_OPTMUS_EXECUTION.md`
- **Data da auditoria:** 2026-12-20
- **Data deste handoff:** 2026-12-21
- **Estado do código:** **nenhum arquivo de código foi alterado** por esta auditoria; apenas este documento foi adicionado em `docs/handoffs/ANTIGRAVITY_AUDIT_OPTMUS_X.md`.
- **Ambiente auditor:** Arch/CachyOS Linux, 16 GB RAM, GCC 16 padrão + GCC 14 (`/usr/bin/g++-14`), CUDA 12.8 em `/opt/cuda-12.8` (CUDA 13.5 em `/opt/cuda`), AMD FirePro W5100 (**sem GPU NVIDIA, sem `nvidia-smi`, sem `libcuda.so.1`**).
- **Ordem sugerida para o próximo agente:**
  1. Corrigir os itens **P0**: `AUD-01`, `AUD-04`, `AUD-02`, `AUD-05`.
  2. Corrigir os itens **P1**: `AUD-06`, `AUD-07`, `AUD-08`, `AUD-03`.
  3. Tratar os itens **P2**: `AUD-09`, `AUD-10`, `AUD-11`.
  4. Executar a suíte sanitizada + testes direcionados de regressão + `python3 tools/check --only docs`.
  5. Aguardar a Tesla P100 física para os itens da Seção 11.

> **Aviso de escopo:** Este ambiente não possui uma Tesla P100 física. Nenhuma afirmação neste documento valida compatibilidade em tempo de execução CUDA, correção numérica na GP100 ou desempenho real.

---

## 1. Resumo executivo

A rodada de 23 commits feita pelo Claude Desktop sobre `8678e40` (33 arquivos alterados, `+4293 / -528` linhas) trouxe avanços concretos e verificáveis:

- Implementou uma CLI C++17 funcional (`strata-optmus`) com subcomandos reais de benchmark e execução direta.
- Encontrou e corrigiu **5 comportamentos indefinidos (UB) reais** nos caminhos de quantização x86 (`engine/src/quant/x86/x86_dots.inc` e `engine/third_party/strata-ggml/ggml/src/ggml-cpu/arch/x86/quants.c`) usando ASan+UBSan, mantendo `tools/check_vendored.py` íntegro.
- Compilou com sucesso o executável completo `strata` para `sm_60` com CUDA 12.8 + `g++-14` e geometria `q4_lite` (confirmado independentemente: **63 imagens ELF, todas `sm_60`**).
- Manteve os 3 jobs automáticos do GitHub Actions verdes no commit `4fd725c` (run `50696952918`).

Entretanto, a auditoria independente identificou **11 problemas concretos** (**0 críticos**, **5 altos**, **4 médios** e **2 baixos**), vários reproduzidos ao vivo em diretórios isolados `/tmp`:

1. **`AUD-01` (Alta):** `strata-optmus config set server.api_key <segredo>` ecoa a chave de API em texto plano em `stdout` (modo texto e `--json`).
2. **`AUD-02` (Alta):** `tools/p100_parity_matrix.py --dump-logits` é estruturalmente incompatível com *native packs* em `generate.cpp`, pois o caminho nativo sai antes de `emit_logits` e deixa o arquivo com **0 bytes**, fazendo o `baseline` falhar e pular toda a matriz. Além disso, `q36_engine.cu` não implementa esse formato de `--dump-logits`.
3. **`AUD-03` (Alta):** No `packaging/arch/PKGBUILD`, `STRATA_BUILD_TESTS=ON` sem `STRATA_PORTABLE=ON` faz o executável `strata` linkar `libggml-cpu.a` compilado com `-march=native` (risco de `SIGILL` entre CPUs); `depends` omite `nvidia-utils`/runtime CUDA 12; `gcc14` está em `optdepends` apesar de ser dependência de build CUDA 12.x; e `cmake --install` depende do wrapper para resolver `/opt/cuda-12.8/lib64` se o `RUNPATH` for removido.
4. **`AUD-04` (Alta):** Em `engine/src/optmus_cli/bench.cpp`, `find_line` para na **primeira** linha iniciada por `"prefill"`, `"decode"` ou `"output"` no stream mesclado `stdout+stderr`. Qualquer log diagnóstico iniciado por `prefill` antes do resumo final faz a execução válida ser descartada como `no_metrics`.
5. **`AUD-05` (Alta):** `stop_managed` e o timeout de `run_command_ex` enviam sinal apenas ao PID direto (não ao grupo `-pid`), podendo deixar `strata-optmus-engine` filho de `server.py` órfão ocupando VRAM após `stop --force` ou timeout; `cmdline_matches_state` casa apenas por basename (`python3` no modo servidor); `process_mgr.cpp:183` pula checagem de `starttime_ticks` se vazio; `instance.json` corrompido é ignorado em silêncio; e falta `flock` contra `launch` concorrente.

**Recomendação geral:** Corrigir os itens `P0` (`AUD-01`, `AUD-04`, `AUD-02`, `AUD-05`) e `AUD-06` antes da chegada da Tesla P100 para evitar vazamento de credenciais em logs de agentes, falha imediata da matriz de paridade no primeiro dia e perda de métricas no benchmark real.

---

## 2. Evidências

### 2.1 Estado do repositório e CI remoto

- `git rev-parse HEAD` == `origin/main` == `4fd725ce9aacc2ed887a025966edca7ddb6c6b70`
- `git status --short`: limpo antes e após a auditoria.
- Intervalo revisado: `8678e40..4fd725c` (23 commits, 33 arquivos).
- **GitHub Actions (run `50696952918` em `4fd725c`):**
  - `CLI under AddressSanitizer + UBSan`: **success**
  - `CPU CLI, tests & packaging checks`: **success**
  - `Docs, registers and links (tools/check docs)`: **success**
  - `CUDA 12.8 sm_60 full-engine compile (manual, no GPU)`: **skipped** (workflow manual)
  - `Whole-engine CPU tests under ASan + UBSan (manual)`: **skipped** (workflow manual)

### 2.2 Arquivos inspecionados

- Documentação/handoffs: `docs/handoffs/CLAUDE_OPTMUS_EXECUTION.md`, `README.md`, `AGENTS.md`, `docs/CLI-OPTMUS.md`, `engine/src/nemochonk_p100/README.md`.
- CLI Optmus X: `engine/src/optmus_cli/{bench.hpp,bench.cpp,commands.cpp,config.cpp,engine_resolver.cpp,hardware.cpp,process_mgr.cpp,xdg_paths.cpp}`.
- Paridade e testes CLI: `tools/p100_parity_matrix.py`, `engine/tests/optmus_cli/{test_optmus_security.py,test_optmus_benchmark.py,test_p100_parity_matrix.py,test_pkgbuild.py}`.
- Engine e quantização: `engine/src/program/generate.cpp` (pontos `--dump-logits`, `STRATA_DUMP_FIRST_LOGITS`, `native_pack`, `prefill`/`decode`), `engine/src/qwen35/{q36_main.cpp,q36_engine.cu}`, `engine/src/quant/x86/x86_dots.inc`, `engine/third_party/strata-ggml/{ggml/src/ggml-cpu/arch/x86/quants.c,UPSTREAM.md}` (`git show 3db1487`).
- Build/CUDA/SM60: `engine/CMakeLists.txt`, `engine/CMakePresets.json`, `engine/cmake/{strata_optmus.cmake,strata_ggml.cmake,backends/cuda.cmake,backends/cpu.cmake}`, `engine/include/strata/kernels/dp4a.hpp`, `engine/src/prefill/prefill.cpp`, `engine/src/kernels/cuda/{h2_expert_sm60.cu,q8_sm60.cuh,qsa_attn_sm60.cuh,fused_gr.cu}`, `.github/workflows/optmus-ci.yml`, `.github/scripts/cuda12_sm60_compile.sh`.
- Geometria e memória: `engine/include/strata/core/{geometry.hpp,geometries/q4_lite.hpp}`, `engine/include/strata/kernels/{kv_q4.hpp,kv_q8.hpp}`, `engine/include/strata/q4lite/q4_ple.hpp`.
- Empacotamento e licenças: `packaging/arch/{PKGBUILD,.SRCINFO,README.md}`, `packaging/bin/strata-optmus-engine.in`, `LICENSE`, `notices/*`, `engine/third_party/*/LICENSE`, `engine/third_party/*/NOTICE.md`, `engine/src/nemochonk/NOTICE.md`.

### 2.3 Verificações e testes executados independentemente

| Verificação | Comando / Método | Resultado observado |
|---|---|---|
| Manifesto vendorizado | `python3 tools/check_vendored.py` | **OK** (`strata-ggml`: 62 arq., 59 upstream, 3 edited; `strata-gguf-py`: 116; `stb`: 2) |
| Documentação e links | `python3 tools/check --only docs` | **PASS** (7/7 em 17 s) |
| ELF / arquiteturas CUDA | `/opt/cuda-12.8/bin/cuobjdump --list-elf engine/build/p100-sm60/strata` | **63 imagens ELF**, **63 `sm_60`**, 0 `sm_70+` (binário de `136M`) |
| Vínculos dinâmicos `strata` | `ldd` + `readelf -d engine/build/p100-sm60/strata` | `NEEDED`: `libcudart.so.12`, `libcuda.so.1`, `libcublas.so.12`, `libcublasLt.so.12`; `RUNPATH`: `/opt/cuda-12.8/lib64`; `libcuda.so.1 => not found` (sem driver NVIDIA) |
| Vínculos dinâmicos `strata-optmus` | `ldd engine/build/p100-sm60/strata-optmus` | Sem dependências CUDA (`libstdc++`, `libm`, `libgcc_s`, `libc`) |
| Geometria compilada | `CMakeCache.txt` + `strings` em `p100-sm60/strata` | `STRATA_GEOMETRY=q4_lite`, `STRATA_EXPERIMENTAL_SM60=ON`, `CMAKE_CUDA_ARCHITECTURES=60` |
| Sanitizers linkados | `ldd engine/build/p100-optmus-cpu-san/{strata-optmus,strata_optmus_cli_test}` | `libasan.so.8` e `libubsan.so.1` confirmados em ambos |
| Contagem e histórico CTest sanitizer | `ctest -N` + `LastTestsFailed.log` + `LastTestsDisabled.log` | 262 testes registrados; 6 falhas pré-fix listadas; 10 skips confirmados (`io_priority_test`, `kq512_parity`, `quant_golden_regen`, `expert_multi_test`, `native_hadamard_test`, `tq_cpu_parity`, `tq_cpu_parity_avx2`, `expert_parity`, `pool_test`, `act_avx512_verify`) |
| Reexecução direcionada ASan+UBSan | `ctest --test-dir engine/build/p100-optmus-cpu-san -R '^(strata_optmus_\|conversation_heap_test\|quant_.*\|iq.*\|gp100_prompt_default_test\|nvfp4_device_dispatch_test\|nvfp4_cpu_parity_packed\|ksigns_lut_sm60_test)'` | **18/18 executados PASS**, 1 skip (`quant_golden_regen`), 0 falhas (81,19 s). *(A suíte completa de 262 testes não foi reexecutada para poupar recursos.)* |
| Sintaxe shell e `.SRCINFO` | `bash -n packaging/arch/PKGBUILD`, `bash -n .github/scripts/cuda12_sm60_compile.sh`, `diff -u .SRCINFO <(makepkg --printsrcinfo)` | **Todos OK** (`namcap` não está instalado neste host) |
| Reproduções direcionadas em `/tmp` | Stubs Python + `strata-optmus` pré-compilado (`p100-optmus-cpu`) + `XDG_*` isolado | Confirmados ao vivo: `AUD-01`, `AUD-04`, `AUD-06`, `AUD-07` (config corrompido, exit `1` em `--engine-bin` inexistente), `AUD-08` (falso positivo `nan` e `argmax` silencioso) |

---

## 3. Problemas encontrados

### `AUD-01` — `config set server.api_key` ecoa o segredo em texto plano
- **Severidade:** Alta
- **Arquivo e linha:** `engine/src/optmus_cli/commands.cpp:850-862`
- **Evidência concreta:** Enquanto `config show` mascara `server.api_key` como `<redacted>`, `config set` imprime `value` diretamente em `stdout` tanto em texto quanto em `--json`. Reproduzido ao vivo em `/tmp` isolado:
  ```json
  {"ok":true,"dry_run":false,"key":"server.api_key","value":"<dummy-redacted>","config_file":"..."}
  ```
- **Impacto:** Vazamento de credencial em scrollback do terminal, logs de CI, histórico de automação e contexto de agentes (Hermes/Tsuna).
- **Condição para reproduzir:** Executar `strata-optmus config set server.api_key <qualquer-valor> [--json]`.
- **Correção recomendada:** Redigir o valor retornado quando `key == "server.api_key"` (ex.: `"<redacted>"` se não vazio), mantendo a gravação real no arquivo `0600`. Adicionar asserção em `engine/tests/optmus_cli/test_optmus_security.py`.
- **Precisa de P100?** Não.

### `AUD-02` — `--dump-logits` em `tools/p100_parity_matrix.py` deixa arquivo vazio em *native packs*
- **Severidade:** Alta
- **Arquivo e linha:** `tools/p100_parity_matrix.py:139-158, 345-350, 381-383`; `engine/src/program/generate.cpp:12997-13021, 32034, 32153-32176, 33324-33334`
- **Evidência concreta:** Em `engine/src/program/generate.cpp:12997`, o próprio comentário documenta: *"a native pack never reaches the per-token dump site"*, e na linha `32034` há `if (native_pack) { spec_pos = pos; break; }`. Logo, passar `--dump-logits` para um *native pack* (como IQ3_XXS) abre o arquivo e não escreve cabeçalho nem linhas (**0 bytes**). O código de `engine/src/program/generate.cpp:33327` usa a variável `STRATA_DUMP_FIRST_LOGITS` para despejar a primeira linha de logits do caminho verify. Adicionalmente, `engine/src/qwen35/q36_engine.cu` não implementa `--dump-logits` nesse formato (`q36ref.cu` tem formato top-2 diferente).
- **Impacto:** Ao rodar `p100_parity_matrix.py --dump-logits` com um modelo IQ3_XXS real na P100, o `baseline` falha com arquivo inválido/vazio e **toda a matriz é pulada (`SKIP`)**.
- **Condição para reproduzir:** Executar a matriz com `--dump-logits` contra um *native pack* real no caminho `generate.cpp`.
- **Correção recomendada:** Suportar `STRATA_DUMP_FIRST_LOGITS` (ou implementar dump de logits no caminho verify de `generate.cpp`) e tratar explicitamente dumps de 0 bytes com mensagem clara indicando a limitação do caminho nativo. Documentar o suporte separado para `q36`.
- **Precisa de P100?** Parcialmente (reprodutível por inspeção/stub; validação final requer a P100 + modelo IQ3_XXS).

### `AUD-03` — Empacotamento Arch Linux: `-march=native` via `ggml-cpu`, `depends` incompletas e `gcc14` em `optdepends`
- **Severidade:** Alta
- **Arquivo e linha:** `packaging/arch/PKGBUILD:9-14, 51-125`; `engine/cmake/strata_ggml.cmake:61`; `engine/build/p100-sm60/build.ninja`
- **Evidência concreta:**
  1. `packaging/arch/PKGBUILD` habilita `STRATA_BUILD_TESTS=ON` sem `STRATA_PORTABLE=ON`. Em `engine/cmake/strata_ggml.cmake:61`, isso força `GGML_NATIVE=ON` (`-march=native`, confirmado no `build.ninja` de `p100-sm60`), e `build.ninja` mostra `strata` linkando `ggml/src/libggml-cpu.a`. Um pacote compilado em CPU AVX-512/Zen4 pode falhar com `SIGILL` em um Xeon X99 (Haswell/Broadwell AVX2).
  2. `depends=('bash' 'gcc-libs' 'glibc')` não reflete `libcuda.so.1` (`nvidia-utils`) nem bibliotecas CUDA 12.x (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`) quando compilado com `STRATA_OPTMUS_CUDA=on`. No Arch oficial, o pacote `cuda` é 13.x (incompatível com `sm_60`).
  3. `gcc14` está apenas em `optdepends`, mas é dependência obrigatória de compilação para `nvcc` 12.8.
  4. `cmake --install` normalmente remove o `RUNPATH` de build (`/opt/cuda-12.8/lib64`) do binário instalado em `/usr/lib/strata-optmus/strata-optmus-engine`, dependendo do wrapper `packaging/bin/strata-optmus-engine.in` definir `LD_LIBRARY_PATH` (se chamado diretamente fora do wrapper, falha ao localizar `libcudart.so.12`).
- **Impacto:** Risco de `SIGILL` entre CPUs diferentes, instalação sem avisar dependências reais de runtime CUDA 12/driver NVIDIA e falha ao invocar o binário direto sem o wrapper.
- **Condição para reproduzir:** Inspecionar `build.ninja` (`grep march= engine/build/p100-sm60/build.ninja`) e `readelf -d` após `cmake --install`.
- **Correção recomendada:** Oferecer `STRATA_OPTMUS_PORTABLE=on|off` (ou compilar o target `strata` separado de `STRATA_BUILD_TESTS=ON` / com `STRATA_PORTABLE=ON` por padrão no pacote), adicionar `nvidia-utils` condicional em `depends` quando `STRATA_OPTMUS_CUDA=on` (ou pacote split `strata-optmus-cuda-git`), documentar claramente a origem do runtime CUDA 12.x e manter `RUNPATH` ou `ld.so.conf.d`/wrapper documentado.
- **Precisa de P100?** Não para corrigir e validar empacotamento; sim para validar runtime CUDA.

### `AUD-04` — Parser de benchmark descarta execução válida quando há linha de log iniciada por `prefill`/`decode`
- **Severidade:** Alta
- **Arquivo e linha:** `engine/src/optmus_cli/bench.cpp:28-42, 230-240`; `engine/src/optmus_cli/commands.cpp:1633-1639`; `engine/src/optmus_cli/hardware.cpp:240`
- **Evidência concreta:** `run_command_ex` mescla `stderr` com `stdout`, e `find_line(text, "prefill", rest)` retorna apenas a **primeira** linha que começa com `"prefill"`. Se essa primeira linha não casar com `parse_tokens_ms_tps()`, `parse_engine_metrics()` não continua procurando nas linhas seguintes. Reproduzido ao vivo com o stub emitindo:
  ```text
  prefill: half2 experts active (sm_60)
  decode                   4 tokens in 100.0 ms  ->  40.00 tok/s
  prefill                  3 tokens in 50.0 ms  ->  60.00 tok/s  (time to first token 50.0 ms)
  ```
  Resultado real do `strata-optmus benchmark`: `"status":"no_metrics"`, `prefill_tps: null`, `decode_tps: null`, exit code `1`.
- **Impacto:** Falsas falhas de benchmark (`no_metrics`) sempre que a engine imprimir avisos/telemetria iniciando por `prefill`, `decode` ou `output` antes das métricas finais.
- **Condição para reproduzir:** Qualquer saída com linha prévia começando por `prefill` antes da linha `<N> tokens in <X> ms -> <Y> tok/s`.
- **Correção recomendada:** Iterar por todas as ocorrências (ou preferir a última linha compatível) em `parse_engine_metrics` até que `parse_tokens_ms_tps` / `parse_token_list` tenha sucesso; idealmente também separar `stdout` e `stderr` ou exigir o padrão completo.
- **Precisa de P100?** Não.

### `AUD-05` — Risco de processos órfãos em `stop --force`/timeout e validação frágil de identidade/corrida em `process_mgr.cpp`
- **Severidade:** Alta
- **Arquivo e linha:** `engine/src/optmus_cli/process_mgr.cpp:34-39, 183, 208, 413-446`; `engine/src/optmus_cli/hardware.cpp:246-247, 306`
- **Evidência concreta:**
  1. `stop_managed` envia `::kill(pid, SIGTERM)` e, em `--force`, `::kill(pid, SIGKILL)` apenas ao PID líder (`pid`), não ao grupo de processos (`-pid`), embora o filho execute `setsid()`. Em `--mode server`, `server.py` lança `strata-optmus-engine` como subprocesso; se `server.py` morrer via `SIGKILL`, o motor filho pode ficar órfão segurando os 16 GB de VRAM.
  2. Em `engine/src/optmus_cli/hardware.cpp:246-247, 306`, `run_command_ex` não cria novo grupo de processos (`setpgid`/`setsid`) e no timeout envia `SIGKILL` apenas para `pid` direto (risco de órfão quando `engine_bin` é o wrapper bash `strata-optmus-engine` ou stub Python que não faz `exec`).
  3. Em `engine/src/optmus_cli/process_mgr.cpp:37`, `cmdline_matches_state` retorna `true` se o basename de qualquer argumento casar com `st.executable` — no modo servidor isso é `"python3"`. Combinado com `process_mgr.cpp:183` (`if (!st.starttime_ticks.empty() && ...)`), se `starttime_ticks` estiver ausente ou corrompido no `instance.json`, qualquer processo `python3` vivo pode ser considerado alvo válido de `stop`.
  4. `engine/src/optmus_cli/process_mgr.cpp:208` ignora silenciosamente `instance.json` corrompido (`load_instance_state` retorna `false`), permitindo um novo `launch` sobrescrever o estado sem aviso.
  5. Ausência de `flock` entre leitura de `instance.json`, `fork()` e gravação do novo estado (corrida entre dois `launch` simultâneos).
- **Impacto:** Possível retenção de VRAM por processo órfão, corrida em automação concorrente e risco teórico de sinalizar processo errado caso `instance.json` esteja sem `starttime_ticks`.
- **Condição para reproduzir:** `launch --mode server`, seguido de `stop --force` (ou `benchmark --timeout 1` contra wrapper com filho).
- **Correção recomendada:** Sinalizar `-pid` (após validar liderança de grupo/sessão) no `stop` e no timeout de `run_command_ex`; falhar fechado se `starttime_ticks` estiver vazio; remover match genérico por basename `python3` em favor do caminho do script/assinatura completa; alertar/falhar em `instance.json` corrompido; proteger `launch`/`stop` com `flock` em arquivo de lock privado.
- **Precisa de P100?** Não.

### `AUD-06` — Regressão em `is_secret_name`: bloqueia `STRATA_PREFILL_YIELD_TOKENS`
- **Severidade:** Média (Regressão)
- **Arquivo e linha:** `engine/src/optmus_cli/engine_resolver.cpp:159-165`
- **Evidência concreta:** A lista de substrings secretas inclui `"TOKEN"`. Como `STRATA_PREFILL_YIELD_TOKENS` é uma variável legítima de tuning do Strata (`engine/src/program/generate.cpp:149, 1612`), ela é classificada como segredo, omitida de `runconfig.json` e redigida no `dry-run` (reproduzido ao vivo com `STRATA_PREFILL_YIELD_TOKENS=1024`). Além disso, palavras comuns de credencial como `BEARER` e `AUTH` não estão na lista.
- **Impacto:** Redução indevida de rastreabilidade/reprodutibilidade em `runconfig.json` para flags de tuning contendo `TOKEN`/`TOKENS`; falsa sensação de filtro completo para nomes com `BEARER`/`AUTH`.
- **Condição para reproduzir:** Exportar `STRATA_PREFILL_YIELD_TOKENS=1024` e executar `strata-optmus launch --mode server ... --dry-run --json`.
- **Correção recomendada:** Filtrar por padrões específicos de sufixo/palavra inteira (`API_KEY`, `ACCESS_TOKEN`, `AUTH_TOKEN`, `BEARER`, `SECRET`, `PASSWORD`, `CREDENTIAL`) ou allowlist explícita para flags numéricas conhecidas como `STRATA_PREFILL_YIELD_TOKENS`.
- **Precisa de P100?** Não.

### `AUD-07` — Inconsistências de configuração, comparabilidade e validação no `benchmark`
- **Severidade:** Média
- **Arquivo e linha:** `engine/src/optmus_cli/commands.cpp:1458, 1494-1497, 1529-1540, 1545, 1582-1589`; `engine/src/optmus_cli/engine_resolver.cpp:189-197`
- **Evidência concreta:**
  1. `commands.cpp:1458` ignora o retorno e `cfg_err` de `load_config_file()`: com `config.toml` contendo `[broken`, `benchmark --dry-run --json` retornou `rc=0` usando defaults silenciosamente (reproduzido ao vivo; `launch` e `config` retornam `rc=2`).
  2. `commands.cpp:1533-1538` não repassa `--vram-reserve-mib`, `--ram-keep-gib`, `--resident-budget-gib`, `--expert-cache` nem `--gpu` de `config.toml` para o motor no benchmark — tornando os resultados potencialmente não comparáveis com `strata-optmus launch`.
  3. `commands.cpp:1494-1497` usa `std::filesystem::is_regular_file(model, ec)` fora de `--dry-run`, rejeitando diretórios Safetensors/GGUF aceitos por `strata-nemochonk-p100` (`nc_main.cpp:225`). Com `--dry-run`, a checagem é pulada e retorna `rc=0`, mascarando o problema até a execução real.
  4. `commands.cpp:1545` usa `paths.nemochonk_bin` (ignorando `--engine-bin` no `--suite nemochonk`; confirmado no output do `--dry-run` em `/tmp`, que montou `argv` com `strata-nemochonk-p100`).
  5. `commands.cpp:1529` grava prompts sintéticos longos em nome determinístico compartilhado `prompts/synthetic-pp<N>.tokens` (ou `explicit.tokens`) sem limpeza nem isolamento por PID/execução — execuções concorrentes colidem.
  6. `engine_resolver.cpp:189-197` não valida se `engine_bin_override` existe e é executável; `--engine-bin /inexistente` em `benchmark` retorna `rc=1` (`RuntimeError`) em vez de `rc=3` (`MissingDependency`) (reproduzido ao vivo).
- **Impacto:** Benchmarks com configuração inválida passando silenciosamente, parâmetros de memória diferentes do `launch`, falha real com diretórios no Nemochonk, `--engine-bin` ignorado no Nemochonk e código de saída incorreto para agentes.
- **Condição para reproduzir:** Testar com `config.toml` malformado, `--suite nemochonk --model <dir>` (sem `--dry-run` para ver a rejeição; com `--dry-run` para ver `strata-nemochonk-p100` no `argv`) e `--engine-bin /tmp/does-not-exist`.
- **Correção recomendada:** Propagar erro de `load_config_file` com exit `2`; repassar flags de orçamento de memória e GPU de `config.toml` (e registrar no JSON); aceitar diretórios em `--suite nemochonk`; usar `--engine-bin` quando passado ou documentar/criar flag própria `--nemochonk-bin`; usar arquivos temporários únicos (`mkstemp`) removidos ao final; validar executável e retornar exit `3`.
- **Precisa de P100?** Não.

### `AUD-08` — Risco de OOM, falso positivo de `NaN/Inf`, `argmax` silencioso e formato `q36` em `tools/p100_parity_matrix.py`
- **Severidade:** Média
- **Arquivo e linha:** `tools/p100_parity_matrix.py:87, 143-156, 355, 394-425`
- **Evidência concreta:**
  1. **Memória:** `read_logits_dump` faz `data = path.read_bytes()` e depois `vals.frombytes(data[8:])` (cópia **2×** em RAM) e mantém baseline + candidato simultaneamente em memória. Para Qwen4 (`n_vocab = 248320`, `float32` ≈ `0,993 MB/linha`): um dump de 4096 posições de prompt ocupa **~4 GB por arquivo**, ultrapassando **10–12 GB de RAM** em Python — risco severo de OOM em host com 16 GB DDR4.
  2. **Falso positivo `NaN/Inf`:** `NONFINITE_WORD_RE` varre todo `stdout+stderr`. Reproduzido ao vivo: um path `/models/nan-model/qwen4.gguf` fez o `baseline` retornar `FAIL` com `log_nonfinite: true` e pulou `iq_xmad`.
  3. **`argmax` silencioso:** Reproduzido ao vivo: quando a linha 0 troca `argmax` (`0 -> 1`) com diferença máxima `0.001 <= logit_tol (0.01)`, a matriz retorna `"ok": true` e `"status": "PASS"` com `"argmax_mismatch_rows": 1`.
  4. **Perf `q36`:** `parse_perf` não reconhece a linha `strata-q36: prompt ...`.
- **Impacto:** Risco real de OOM em testes com prompts longos, falsos negativos/positivos na validação na P100 e perda de telemetria para modelos `qwen35moe`.
- **Condição para reproduzir:** Passar caminho contendo palavra `nan` ou testar dump onde `argmax` muda dentro de `logit_tol` (ambos reproduzidos ao vivo).
- **Correção recomendada:** Comparar dumps em *streaming* linha a linha (ou `mmap`), restringir regex de `NaN/Inf` a linhas de aviso/erro numéricas (não paths), falhar (ou exigir flag explícita `--allow-argmax-flip`) quando `argmax_mismatch_rows > 0`, e adicionar regex para `strata-q36`.
- **Precisa de P100?** Não.

### `AUD-09` — Hardening incompleto de symlinks/TOCTOU em utilitários auxiliares
- **Severidade:** Média
- **Arquivo e linha:** `engine/src/optmus_cli/xdg_paths.cpp:151-157, 291-299`; `engine/src/optmus_cli/commands.cpp:1869-1885`; `engine/src/optmus_cli/bench.cpp:134-141`
- **Evidência concreta:**
  - `truncate_private_file` (`engine/src/optmus_cli/xdg_paths.cpp:291-299`) não faz `fstat` (`S_ISREG`, `st_uid == geteuid()`) nem `fchmod(0600)` (diferente de `open_private_append`, que está correto).
  - `engine/src/optmus_cli/commands.cpp:1869` chama `file_exists(log_path)` antes de `truncate_private_file`: para um symlink quebrado, `logs --clear` retorna sucesso silencioso sem alertar.
  - `cmd_logs` (`engine/src/optmus_cli/commands.cpp:1885`) abre `log_path` com `std::ifstream` (segue symlinks sem `O_NOFOLLOW` nem checagem de `st_uid`).
  - `load_token_file` (`engine/src/optmus_cli/bench.cpp:134-141`) encadeia `is_regular_file` → `file_size` → `read_text_file` (TOCTOU e segue symlinks).
  - `ensure_private_dir` (`engine/src/optmus_cli/xdg_paths.cpp:151-157`) usa `::stat` e `::chmod` por path (TOCTOU same-user; limitação documentada em `docs/CLI-OPTMUS.md:193-196`).
- **Impacto:** Risco local baixo/médio (especialmente em diretórios XDG controlados pelo próprio usuário, mas relevante se `XDG_*` for compartilhado ou mal configurado).
- **Condição para reproduzir:** Apontar `strata-optmus.log` para symlink quebrado e rodar `strata-optmus logs --clear`; apontar para symlink em `logs --lines`.
- **Correção recomendada:** Abrir via `open(..., O_NOFOLLOW | O_CLOEXEC)` + `fstat` (`S_ISREG`, `st_uid`) + `fchmod(0600)` em `truncate_private_file`, `cmd_logs` e `load_token_file` (usando `fstat` para limite de tamanho).
- **Precisa de P100?** Não.

### `AUD-10` — Licenças/notices omitidos na instalação e artefatos grandes herdados no Git
- **Severidade:** Baixa
- **Arquivo e linha:** `engine/cmake/strata_optmus.cmake:151-157`; `packaging/arch/PKGBUILD:3`; árvore Git (`docs/bench-results/`, `docs/media/`)
- **Evidência concreta:**
  - `cmake --install --component optmus` instala apenas 3 arquivos (`LICENSE`, `notices/P100-STRATA-SPECIAL-KERNELS.txt`, `notices/QR0N-P100-STRATA.txt`), omitindo `notices/DFLASH2-TJM8874-MIT.txt`, `notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt`, `notices/QWEN4-35B-A3B-APACHE-2.0.txt` e `engine/third_party/zstd-dec/LICENSE` (BSD-3-Clause, embora `libstrata_zstd_dec.a` seja linkado em `strata`).
  - `packaging/arch/PKGBUILD:3` mantém `pkgver=0.1.0.r2.gcffc15c` estático (a função `pkgver()` atualiza corretamente no `makepkg`).
  - O repositório rastreia `41,5 MiB` em `docs/bench-results/` e `9,6 MiB` em `docs/media/pagoda-preview.webp`, herdados do upstream e sem relação com a P100.
- **Impacto:** Atribuição incompleta no pacote instalado (`zstd-dec` BSD / notices Apache-2.0) e clones mais pesados que o necessário.
- **Condição para reproduzir:** Conferir lista de instalação em `engine/cmake/strata_optmus.cmake:151` vs `build.ninja` (`libstrata_zstd_dec.a`).
- **Correção recomendada:** Incluir `engine/third_party/zstd-dec/LICENSE` e os notices Apache-2.0/MIT aplicáveis em `engine/cmake/strata_optmus.cmake`. Avaliar limpeza futura de mídias/benchmarks antigos sem reescrever histórico publicado.
- **Precisa de P100?** Não.

### `AUD-11` — `STRATA_CUBLASLT_MXFP8` habilitado em build `sm_60` e CI manual ainda não validado no GitHub
- **Severidade:** Baixa
- **Arquivo e linha:** `engine/cmake/backends/cuda.cmake:91-95`; `.github/workflows/optmus-ci.yml:138`
- **Evidência concreta:** Sempre que `CUDA >= 12.8`, `cuda.cmake` define `STRATA_CUBLASLT_MXFP8=1` e linka `libcublasLt.so.12`, mesmo quando `CMAKE_CUDA_ARCHITECTURES=60` (MXFP8 exige GPUs muito mais novas; felizmente o caminho é protegido por `STRATA_PF_MXFP8=1` em runtime). Além disso, o job manual `CUDA 12.8 sm_60 full-engine compile` no GitHub Actions nunca foi executado (`skipped` no run `50696952918`) e instala `g++-14`/`gcc-14` via `apt-get` sem pin de versão ou retry.
- **Impacto:** Dependência dinâmica `libcublasLt.so.12` desnecessariamente pesada no binário `strata` (embora inativa sem a env var) e risco potencial de falha operacional na primeira execução manual do CI no GitHub.
- **Condição para reproduzir:** Conferir `readelf -d engine/build/p100-sm60/strata` e status do job em `gh run view 50696952918`.
- **Correção recomendada:** Condicionar `STRATA_CUBLASLT_MXFP8` a arquiteturas que suportem MXFP8 (ou manter `OFF` quando `STRATA_EXPERIMENTAL_SM60` e apenas `sm_60`/`sm_70` estiverem na lista); disparar uma execução manual do workflow para validar em runner GitHub.
- **Precisa de P100?** Apenas para confirmar ausência de efeitos colaterais em runtime.

---

## 4. Correções do Claude verificadas

| Item do handoff (`docs/handoffs/CLAUDE_OPTMUS_EXECUTION.md`) | Classificação | Evidência independente |
|---|---|---|
| Correção dos 5 UBs em `x86_dots.inc` e `quants.c` (`3db1487`) | **Confirmada** | Diff revisado: casts `(uint32_t) signs[k] << 16` e cargas `memcpy` (`STRATA_LD_U32` / `uint32_t aux_buf[3]`) preservam exatamente a matemática little-endian/x86 sem UB. 18/18 testes direcionados sob ASan+UBSan passaram. |
| Override `quarantine_size_mb=0` em `conversation_heap_test` | **Confirmada** | Restrito apenas a `conversation_heap_test` em `engine/CMakeLists.txt`; justificativa técnica correta (teste mede RSS devolvido ao OS). Passou em 4,76 s sob ASan+UBSan. |
| Atualização do manifesto vendorizado (`UPSTREAM.md`) | **Confirmada** | `python3 tools/check_vendored.py` passou (`edited` registrado corretamente para `quants.c`). |
| 262 testes registrados / 10 skips justificados | **Confirmada** *(reexecução parcial)* | `ctest -N` = 262; `LastTestsDisabled.log` confirma os 10 skips (AVX-512/IOPRIO/golden regen). 19 testes direcionados reexecutados (18 pass, 1 skip); suíte completa de 262 não foi reexecutada para poupar recursos. |
| `strata-optmus benchmark` real com `--kernel`, `--pp`, `--tg`, `--repeats` | **Parcial** | Encaminhamento de `--kernel` e limpeza de flags P100 no baseline funcionam (teste passa); porém, ver `AUD-04` (parser quebra com log `prefill`) e `AUD-07` (ignora config corrompido, não repassa limites de RAM/VRAM/GPU, rejeita diretório no Nemochonk fora de `--dry-run`, ignora `--engine-bin` no Nemochonk, arquivo compartilhado fixo, exit code `1`). |
| Modo direto (`launch --mode engine -- --tokens ...`) | **Confirmada** | Validação de tokens, foreground acoplado e propagação de exit code confirmados em `strata_optmus_benchmark_test`. |
| Segurança (`0600`/`0700`, `O_NOFOLLOW`, `config show`, API key em env) | **Parcial** | `setup`, `runconfig.json`, `instance.json`, `open_private_append` e `config show` estão bem protegidos (testes passam); porém `config set server.api_key` vaza o segredo (`AUD-01`) e há lacunas em `truncate_private_file`/`cmd_logs`/`load_token_file` (`AUD-09`) e `process_mgr.cpp` (`AUD-05`). |
| Fix do Codex para credenciais `STRATA_*` herdadas do shell | **Regressão encontrada** | `STRATA_API_KEY` e `STRATA_FOO_TOKEN` de fato deixaram de vazar em `runconfig.json`, mas a substring `"TOKEN"` em `is_secret_name` passou a bloquear indevidamente `STRATA_PREFILL_YIELD_TOKENS` (`AUD-06`). |
| Matriz de paridade (`tools/p100_parity_matrix.py`) | **Parcial** | Lógica offline e testes com stub passam; porém `--dump-logits` falha em *native packs* (`AUD-02`), além de risco de OOM, falso positivo de `nan`/`inf` em paths e `argmax` silencioso (`AUD-08`). |
| Build CUDA 12.8 `sm_60` (`63` imagens ELF `sm_60`, `q4_lite`) | **Confirmada** *(compilação/link apenas)* | `cuobjdump` confirmou exatamente 63 ELF `sm_60` (136M), `q4_lite` em `CMakeCache.txt` e `strings`. Runtime/numérica/perf **não testados** (sem GPU). |
| Arch Linux `PKGBUILD` e `.SRCINFO` | **Parcial** | `bash -n` OK, `.SRCINFO` sincronizado com `makepkg --printsrcinfo`, sem `sudo`/downloads remotos, separação de `/usr/bin/strata`. Porém `-march=native` via `ggml-cpu`, `depends` CUDA 12/`nvidia-utils` e `gcc14` em `optdepends` (`AUD-03`), mais licenças omitidas (`AUD-10`). |
| CI automático em `4fd725c` (run `50696952918`) | **Confirmada** | 3 jobs automáticos `success`; 2 jobs manuais `skipped` conforme esperado. |

---

## 5. Riscos de segurança

| Controle | Estado | Observações concretas |
|---|---|---|
| Permissões `0600`/`0700` | Bom | `setup` cria/aperta dirs `0700` e `config.toml`/`runconfig.json`/`instance.json`/logs `0600` mesmo sob `umask 000`. |
| Proteção contra symlinks | Parcial | `open_private_append` e escrita atômica recusam symlinks (`O_NOFOLLOW`); `truncate_private_file`, `cmd_logs` (`std::ifstream`) e `load_token_file` não (`AUD-09`). |
| TOCTOU | Baixo/Médio | `ensure_private_dir` usa `stat`+`chmod` por path; `load_token_file` usa `is_regular_file`+`file_size`+leitura; `logs --clear` checa `file_exists` antes de abrir (`AUD-09`). |
| Escrita atômica | Bom | `write_private_file_atomic` usada em `config.toml`, `instance.json`, `runconfig.json` e `benchmark --save`. |
| Condições de corrida | Médio | Falta `flock` em `launch_managed` e nomes compartilhados fixos em `prompts/synthetic-ppN.tokens` (`AUD-05`, `AUD-07`). |
| Vazamento de API keys (`config set`) | **Alto** | `config set server.api_key` imprime a chave em texto plano em `stdout` e `--json` (`AUD-01`). |
| Vazamento por `argv` | Bom | No modo servidor a chave vai apenas via env `STRATA_API_KEY`, ausente de `argv` (`ps`). |
| Vazamento por env/logs/`runconfig.json` | Bom *(com regressão)* | `STRATA_API_KEY` omitido de `runconfig.json`, `instance.json`, `dry-run` e `status --json`; porém `is_secret_name` bloqueia `STRATA_PREFILL_YIELD_TOKENS` e omite `BEARER`/`AUTH` (`AUD-06`). |
| Validação de PID e identidade | Médio/Alto | Se `starttime_ticks` estiver vazio no `instance.json`, é ignorado; `cmdline_matches_state` casa basename `python3` (`AUD-05`). |
| Encerramento seguro de subprocessos | Alto | `stop --force` e timeout de `run_command_ex` não sinalizam grupo `-pid`, podendo deixar engine filha órfã (`AUD-05`). |
| Paths maliciosos / injeção | Bom | Execução via `execvp` sem shell; sem interpolação de comandos. |
| Arquivos existentes corrompidos | Médio | `instance.json` corrompido é ignorado em `launch_managed`; `config.toml` corrompido é ignorado em `benchmark` (`AUD-05`, `AUD-07`). |

---

## 6. CUDA/Pascal (`sm_60` / GP100)

É fundamental separar o que foi comprovado do que permanece não validado:

1. **Compilação de kernels:** **Confirmada** (executável presente em `engine/build/p100-sm60/strata`, `136M`).
2. **Linkagem:** **Confirmada** (`libcudart.so.12`, `libcuda.so.1`, `libcublas.so.12`, `libcublasLt.so.12`, `RUNPATH=/opt/cuda-12.8/lib64`).
3. **Presença de código `sm_60`:** **Confirmada** (`cuobjdump --list-elf` reportou **63 imagens ELF, todas `sm_60`**, zero `sm_70+`). Geometria `q4_lite` confirmada em `CMakeCache.txt` e binário.
4. **Compatibilidade em tempo de execução:** **NÃO TESTADA** (sem GPU NVIDIA / `libcuda.so.1`).
5. **Correção numérica:** **NÃO TESTADA** (risco de overflow/drift em FP16/HFMA2 em contextos longos).
6. **Desempenho real:** **NÃO TESTADO**.

### Intrínsecos e guards revisados
- `engine/include/strata/kernels/dp4a.hpp`: abaixo de `sm_61`, `STRATA_DP4A` emula `__dp4a` com 4 instruções PTX `vmad.s32.s32.s32`; abaixo de `sm_70`, `strata_spin_pause()` omite `__nanosleep`.
- `engine/src/kernels/cuda/fused_gr.cu`: usos de `cp.async` estão protegidos por `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)`.
- `engine/cmake/backends/cuda.cmake`: `strata_pf_fp4` compila stubs `*_absent.cpp` em CUDA < 13.0; `prefill_decode_golden` é corretamente omitido quando há arch < `sm_75`.
- `STRATA_CUBLASLT_MXFP8`: definido indevidamente em `sm_60` com CUDA 12.8 (`AUD-11`), mas desativado em runtime sem `STRATA_PF_MXFP8=1`.
- Workflows CI: `.github/scripts/cuda12_sm60_compile.sh` usa `set -euo pipefail`, valida CUDA 12.x e GCC 14, compila `p100-sm60` e verifica `sm_60` sem exigir GPU física — porém ainda não foi disparado no runner GitHub.

### Metodologia recomendada para calibrar `logit_tol` (substituindo o placeholder `1e-2`)
1. Medir primeiro `baseline_repeat` em 2–3 prompts curtos/médios com `--greedy` para estabelecer o piso real de não-determinismo (`max_abs_diff_repeat`).
2. Usar limites separados por família de kernel: caminhos inteiros/FP32 (`STRATA_IQ_SM60_IMPL=xmad`, `SMEM_GRID`, `SMEM_SIGNS`) devem ter tolerância apertada (ex.: `5×`–`10×` o piso de `baseline_repeat`, esperando `argmax_mismatch_rows == 0`); caminhos FP16/HFMA2 (`hfma2`, `pf_h2_sm60`, `q8_hfma2`, `attn_hfma2`, `scores_hfma2`, `hgemm_sm60`) exigem avaliação de *top-1* (`tokens match`), *margin-aware argmax* em posições quase empatadas e erro relativo/absoluto separado por prompt curto vs longo (para flagrar overflow FP16).

---

## 7. Arch Linux (`strata-optmus-git`)

- **Sintaxe e metadados:** `bash -n packaging/arch/PKGBUILD` OK; `diff -u .SRCINFO <(makepkg --printsrcinfo)` sem diferenças; sem uso de `sudo` ou downloads remotos; separação limpa de `/usr/bin/strata` (CLI em `/usr/bin/strata-optmus`, wrapper em `/usr/bin/strata-optmus-engine`, engine em `/usr/lib/strata-optmus/strata-optmus-engine`, módulos Python em `/usr/share/strata-optmus/terminal/`, completions Bash e Fish).
- **Dependências reais vs declaradas:** falta declarar `nvidia-utils` (`libcuda.so.1`) e runtime CUDA 12.x (`libcudart.so.12`/`libcublas.so.12`/`libcublasLt.so.12`) para builds CUDA (Arch oficial distribui `cuda` 13.x); `gcc14` deveria estar documentado/tratado como dependência de build quando CUDA 12.x é selecionado (`AUD-03`).
- **Portabilidade (`-march=native` vs `STRATA_PORTABLE=ON`):**

| Estratégia | Prós | Contras | Recomendação |
|---|---|---|---|
| Manter `GGML_NATIVE=ON` (`-march=native`) | Desempenho CPU máximo na máquina que compilou | Pacote não redistribuível; risco de `SIGILL` em outra CPU | Aceitável apenas para `makepkg -si` local com aviso explícito |
| `STRATA_PORTABLE=ON` (`GGML_NATIVE=OFF`, AVX2 baseline) | Seguro em qualquer CPU x86-64 AVX2 (inclui Xeon X99 Haswell/Broadwell) | Pode perder otimizações específicas AVX-512 em CPUs mais novas | Recomendado para pacotes redistribuíveis |
| Variável `STRATA_OPTMUS_PORTABLE=on\|off` + desacoplar `ggml-cpu` do `strata` release | Reúne o melhor dos dois mundos | Pequena mudança no `PKGBUILD` | **Melhor opção** |

- **Licenças instaladas:** ver `AUD-10` (incluir `zstd-dec` BSD e notices Apache-2.0/MIT faltantes).

---

## 8. Licenciamento e distribuição pública

- **Licença principal:** MIT (`LICENSE`, Copyright 2026 Niko1221 e contribuidores).
- **Notices P100:** `notices/P100-STRATA-SPECIAL-KERNELS.txt` (MIT, `zzzprojectpage`, commit `eb3d2e474`) e `notices/QR0N-P100-STRATA.txt` (MIT, `qr0n`).
- **Outras licenças identificadas:** Apache-2.0 (`notices/QWEN4-35B-A3B-APACHE-2.0.txt`, `notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt`), BSD-3-Clause (`engine/third_party/zstd-dec/LICENSE`), MIT (`strata-ggml`, `strata-gguf-py`, `sfnx`, `gufo`, `libstrix`, `dflash2-tjm8874`, `katex`, `engine/src/nemochonk/NOTICE.md`), dual MIT/PD (`stb`). **Nenhum arquivo GPL/LGPL/AGPL encontrado** em `LICENSE`, `notices/` ou `engine/third_party/`.
- **Itens pendentes de verificação (sem presumir infração):**
  - `tools/packaging/notices/intel-oneapi/*` (textos de licença proprietária da Intel herdados do upstream para bundles SYCL) — confirmar se são necessários no fork P100.
  - Garantir redistribuição de `engine/third_party/zstd-dec/LICENSE` e notices Apache-2.0/MIT no pacote Arch (`AUD-10`).
  - Avaliar se `docs/bench-results/` (`41,5 MiB`) e `docs/media/pagoda-preview.webp` (`9,6 MiB`) devem permanecer rastreados no fork.

---

## 9. Memória e VRAM — Qwen4-35B-A3B-GSQ-RCO ISTA IQ3_XXS

**Alvo:** Xeon X99 + Tesla P100 PCIe **16 GB VRAM** + **16 GB DDR4** + NVMe + Arch Linux (KDE Plasma).

**Geometria `q4_lite` (`engine/include/strata/core/geometries/q4_lite.hpp`):** 40 camadas (30 GDN + 10 QSA), `n_embd = 2048`, `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `idx_key_dim = 128`, `idx_block = 4`, `ssm_v_heads = 32`, `ssm_state_size = 128`, `ssm_d_conv = 4`, `n_expert = 256` (top-8), `n_ff = 512`, `n_vocab = 248320`, `n_mtp_layers = 1`.

### Distinção de domínios de memória
- **Disco (GGUF / packs):** apenas os experts roteados em IQ3_XXS (3,0625 bpw, `98 B`/256 pesos × 10.240 experts) somam **~11,48 GiB**. Somando embeddings/output head (`248320 × 2048`), camadas densas, shared experts e MTP (`blk.40`), o modelo tende a ocupar ~14–18 GB em disco (sem contar tabela PLE opcional em NVMe).
- **Memória virtual (`mmap`):** tipicamente reflete o tamanho em disco (~15–18 GB virtuais); não implica consumo igual de RSS se acessada sob demanda.
- **VRAM (16 GB P100):** precisa acomodar contexto CUDA + camadas densas/head + KV cache + estado GDN (**62,81 MiB** fixos) + workspace de prefill + fração residente dos experts roteados. Os pesos inteiros **não** cabem todos junto com buffers de contexto longo.
- **RAM física (16 GB DDR4):** o OS + KDE Plasma já consomem ~2–4 GB. Buffers *pinned*, *conversation cache* e *host experts* precisam dividir os ~12–14 GB restantes.

### Dimensionamento estático: KV cache (10 QSA) + Indexer FP32 (`1.280 B/tok`) + GDN (`62,81 MiB` fixos)

| Contexto | FP16 (`20.480 B/tok` KV) | INT8 (`10.560 B/tok` KV) | Q4_0 (`5.760 B/tok` KV) |
|---|---|---|---|
| **16K** (16.384) | 402,8 MiB (0,39 GiB) | 247,8 MiB (0,24 GiB) | 172,8 MiB (0,17 GiB) |
| **32K** (32.768) | 742,8 MiB (0,73 GiB) | 432,8 MiB (0,42 GiB) | 282,8 MiB (0,28 GiB) |
| **64K** (65.536) | 1.422,8 MiB (1,39 GiB) | 802,8 MiB (0,78 GiB) | 502,8 MiB (0,49 GiB) |
| **128K** (131.072) | 2.782,8 MiB (2,72 GiB) | 1.542,8 MiB (1,51 GiB) | 942,8 MiB (0,92 GiB) |
| **256K** (262.144) | 5.502,8 MiB (5,37 GiB) | 3.022,8 MiB (2,95 GiB) | 1.822,8 MiB (1,78 GiB) |

*(Fórmulas exatas de `engine/include/strata/kernels/kv_q8.hpp:46-48` e `engine/include/strata/kernels/kv_q4.hpp:33-38`; não incluem workspaces temporários de prefill, fragmentação CUDA nem buffers de atenção.)*

### Riscos principais de OOM
1. **16 GB DDR4 sob KDE Plasma:** `resident_budget_gib=8.0` + `conversation_cache_mib=1024` + memória *pinned* podem provocar swap ou OOM-kill. Recomenda-se manter `--ram-keep-gib` >= 3–4 GiB e reduzir `--conversation-cache-mib` na primeira subida.
2. **Picos de VRAM no prefill (64K–256K):** usar `--kv-grow` / chunks conservadores de prefill e reservar VRAM explícita (`--vram-reserve-mib`).
3. **256K com KV Q4_0:** embora o KV+Indexer+GDN some apenas ~1,78 GiB, **256K com KV Q4_0 é uma meta experimental de validação**, não uma garantia de operação nem de estabilidade numérica na P100.
4. **Streaming NVMe + PLE:** depende de throughput aleatório/sequencial do SSD e *page cache* disputando RAM com o modelo; nenhuma taxa em tok/s é estimada aqui.

---

## 10. Plano de correções (prioridade e esforço)

| Prioridade | IDs | Ação resumida | Esforço |
|---|---|---|---|
| **P0 (pré-P100)** | `AUD-01` | Redigir `server.api_key` na saída de `config set` + teste de regressão | Baixo |
| **P0 (pré-P100)** | `AUD-04` | Corrigir `parse_engine_metrics` em `bench.cpp` para escanear todas as linhas compatíveis | Baixo |
| **P0 (pré-P100)** | `AUD-02` | Adaptar `p100_parity_matrix.py` para `STRATA_DUMP_FIRST_LOGITS` (ou dump no verify) em *native packs* e tratar arquivo vazio | Médio |
| **P0 (pré-P100)** | `AUD-05` | Sinalizar grupo `-pid` em `stop`/timeout, endurecer `starttime_ticks`/`cmdline_matches_state`, alertar em `instance.json` corrompido e usar `flock` | Médio |
| **P1 (curto prazo)** | `AUD-06` | Refinar `is_secret_name` para não bloquear `STRATA_PREFILL_YIELD_TOKENS` e incluir `BEARER`/`AUTH` | Baixo |
| **P1 (curto prazo)** | `AUD-07` | Validar `config.toml` em `benchmark`, repassar flags de RAM/VRAM/GPU, aceitar diretório em `nemochonk`, respeitar `--engine-bin` no `nemochonk`, usar temp files únicos e retornar exit `3` para binário ausente | Médio |
| **P1 (curto prazo)** | `AUD-08` | Leitura streaming/`mmap` de dumps de logits, regex mais estrita para `NaN/Inf`, falhar em `argmax_mismatch_rows > 0`, suportar perf `q36` | Médio |
| **P1 (curto prazo)** | `AUD-03` | `STRATA_OPTMUS_PORTABLE` / evitar `-march=native` acidental em `strata`, ajustar `depends` CUDA 12/`nvidia-utils` e mover `gcc14` para build dep | Médio |
| **P2 (médio prazo)** | `AUD-09` | Usar `O_NOFOLLOW` + `fstat` em `truncate_private_file`, `cmd_logs` e `load_token_file` | Baixo |
| **P2 (médio prazo)** | `AUD-10` | Incluir `zstd-dec` BSD e notices Apache-2.0/MIT no `cmake --install`; avaliar limpeza de `docs/bench-results/` | Baixo |
| **P2 (médio prazo)** | `AUD-11` | Não definir `STRATA_CUBLASLT_MXFP8` em build puramente `sm_60`/`sm_70`; testar execução manual do CI CUDA no GitHub | Baixo |

---

## 11. Pendências de hardware (requerem Tesla P100 física)

1. Carregar e executar `engine/build/p100-sm60/strata` com driver NVIDIA Pascal (`libcuda.so.1`) e verificar ausência de `CUDA_ERROR_NO_BINARY_FOR_GPU` / erros de kernel.
2. Rodar `tools/p100_parity_matrix.py` (após corrigir `AUD-02` e `AUD-08`): `baseline_repeat` primeiro, depois cada flag isolada (`STRATA_IQ_SM60_IMPL=xmad`, `hfma2`, `SMEM_GRID`, `SMEM_SIGNS`, `STRATA_PF_H2_SM60`, `STRATA_ATTN_SM60_HFMA2`, `STRATA_SCORES_SM60_HFMA2`, `STRATA_Q8_SM60_HFMA2`, `STRATA_GR_Q8_SM60`, `STRATA_HGEMM_SM60`).
3. Verificar overflow/drift numérico em caminhos FP16/HFMA2 em contextos crescentes (16K → 32K → 64K → 128K → 256K) e calibrar `logit_tol`.
4. Medir consumo real de VRAM, RAM RSS, swap e I/O NVMe com `Qwen4-35B-A3B-GSQ-RCO ISTA IQ3_XXS` (INT8 e Q4_0).
5. Executar benchmarks reproduzíveis reais (`strata-optmus benchmark --kernel xmad` vs `hfma2` vs baseline) após corrigir `AUD-04` e `AUD-07`.

---

## 12. Nota técnica

| Dimensão | Nota | Justificativa resumida |
|---|---|---|
| **Arquitetura e manutenção** | **8,0 / 10** | Design opt-in limpo para `sm_60`, CLI C++17 desacoplada de CUDA, `CMakePresets` claros e boa separação do Strata original. |
| **Qualidade e cobertura de testes** | **7,8 / 10** | Ótima iniciativa ASan+UBSan com 5 UBs reais corrigidos e testes offline com stubs; descontos por `AUD-02` (não testado contra *native pack* real), `AUD-04` e `AUD-07`. |
| **Segurança** | **6,8 / 10** | Boa base (`0600`/`0700`, `O_NOFOLLOW`, env em vez de `argv`), mas penalizada por `AUD-01` (eco de API key em `config set`), `AUD-05` (`stop`/PID/corrida) e `AUD-09`. |
| **Empacotamento** | **6,5 / 10** | `PKGBUILD` limpo, sem `sudo` e com `.SRCINFO` sincronizado; penalizado por `-march=native` acidental via `ggml-cpu`, `depends` CUDA 12/`nvidia-utils`, `gcc14` em `optdepends` (`AUD-03`) e licenças faltantes (`AUD-10`). |
| **Preparação para a Tesla P100** | **7,2 / 10** | Binário `sm_60` `q4_lite` compilado e verificado (63 ELF `sm_60`), mas ainda exige corrigir `AUD-02`/`AUD-04`/`AUD-08` para validação tranquila no primeiro dia com a placa. |
| **Desempenho** | **NÃO ATRIBUÍDA** | Nenhuma medição em hardware real Tesla P100 foi realizada. |
