# p100-strata-optmus-X

[![Read in English](https://img.shields.io/badge/lang-English-blue)](README.md)

Um fork **opcional (opt-in)** para **Tesla P100 (`sm_60`)** do [Strata](https://github.com/Niko1221/Strata) (baseado em `v0.2.35`), que reúne otimizações comunitárias para Pascal em uma base de código limpa e controlada por chaves (switches).

> **Status: a branch `v0.2.41` foi validada em hardware real de Tesla P100 (2026-12-29); esta branch `main` (`v0.2.35`) não foi.**
>
> Todos os testes de GPU, números e gráficos abaixo vêm da porta `v0.2.41` na branch [`p100-optmus-0241-special-mitnc`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0241-special-mitnc) ([docs/P100_BENCHMARKS.md](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/P100_BENCHMARKS.md)), **não** do código opcional `v0.2.35` desta branch `main`.
>
> Nota de licença: esta branch `main` (`v0.2.35`) contém apenas as portas MIT (até `eb3d2e474`). A branch `p100-optmus-0241-special-mitnc`, que produziu estes resultados, também inclui código MIT + NO CLAUDE (`MITNC-1.0`) (a partir de `511a175`), que não é código aberto reconhecido pela OSI; consulte `notices/P100-STRATA-SPECIAL-KERNELS.txt` dessa branch.
>
> Banco de testes: **Tesla P100 PCIe 16 GB**, `Intel Xeon E5-1650 v3`, placa-mãe `X99-XD4`, `16 GB` de RAM do host, compilação `CUDA 12.8`, `q4_lite`. Os itens abaixo, exceto o conjunto com driver padrão, foram medidos no módulo experimental de kernel Rust fora da árvore `NVDriver` (`nvidia_rs`, informando `580.178.04`; build local `e04548fff` com patches GP100 SoftCeiling ainda não publicados) com userspace NVIDIA `580.196.11`, limite de potência de `210 W` e SoftCeiling de `80 °C`. Um conjunto posterior, medido em 2026-12-31 com o módulo de kernel padrão NVIDIA `580.196.11` a `250.00 W`, está publicado na mesma branch. Não há explicação para a diferença em relação aos números anteriores. Rodadas únicas, exceto 16K `IQ2_S` (mediana de 3 rodadas alternadas sem limitação térmica); todos os ganhos em `%` comparam configurações estritamente iguais em quantização, maçã com maçã:
>
> - **16K `IQ3_XXS` (`15,999` tok, `--kv int8 --spec 4`):** **932.85 tok/s de prefill (+40.2%) / 110.83 tok/s de decode (+36.9%)** contra o upstream `0.2.38` sem limitação térmica (`10,240/10,240` experts residentes; paridade greedy 128/128 contra o fork `0.2.38`; prefixo comum de 53/128 contra o upstream `0.2.38`, em que as rodadas MTP de 47 → 41 contribuem para o ganho de +36.9% no decode, ~+19% por rodada).
> - **16K `IQ2_S` (`15,999` tok, `--kv int8 --spec 4`, mediana de 3× alternadas sem limitação térmica):** **942.62 tok/s de prefill (+43.1%) / 119.01 tok/s de decode (+34.2%)** (`-694 MiB` de VRAM, `-4 °C` de pico, `-26.9 W` de média / `-42.2 W` de pico de potência contra o `0.2.38 IQ2_S` sem limitação térmica; uma rodada do `0.2.38` caiu para `1303 MHz` — `13 MHz` abaixo do corte de `1316 MHz` do script — e foi incluída; sem ela o resultado seria `+42.8% / +34.9%`).
> - **106K *Frankenstein* (`106,002` tok, `IQ2_S` + visão na CPU, `--kv q4_0 --spec 4`):** **467.6 tok/s de prefill (+31.5%) / 46.7 tok/s de decode (+30.8%)** (`-820 MiB` de VRAM contra `0.2.38 IQ2_S`; `5/5` de acerto nas duas versões — 4 respostas factuais + frase final exata; rodadas únicas, sem pareamento de temperatura: `0.2.38` começou a `55 °C`, `0.2.41` a `69 °C`).
> - **256K `INT8` (`211,848` tok, `81%` de 256K, `IQ2_S` + visão na CPU, `--kv int8 --kv-resident 65536 --spec 4`):** **512.9 tok/s de prefill / 61.9 tok/s de decode**, **9/9 de acerto exato** (`14,170 MiB` de VRAM, `91.1 W` de média, `0` Xids). O prompt repete *Frankenstein* duas vezes + 3 blocos de agulha plantados; custo no host de `16 GB` de RAM: `2.58 GiB` de RAM pinada para o cache KV INT8, `12,921 MiB` de pico de swap (`12,276 MiB` já usados no início) e `18.3 GB` de leitura de disco durante a requisição.
> - **Driver padrão `580.196.11`, `250.00 W` (2026-12-31, `IQ2_S`, `--kv int8`, n=1):** 16K **946.65 / 114.83**, 40K **932.87 / 115.94**, 223K **890.39 / 114.34**, 256K tokens **879.42 / 118.85** tok/s de prefill / decode. Não há explicação para a diferença em relação aos números anteriores. [docs/P100_STOCK_DRIVER_2026-12-31.md](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/P100_STOCK_DRIVER_2026-12-31.md).
> - **Resistência contínua de 1 hora com agente ativo (`IQ3_XXS`, `3,715 s` @ telemetria `1 Hz`):** **78 turnos**, **123,251 tokens** a **50.3 tok/s** de média ponderada, pico de **122,763 tokens em voo (93.7% de 128K)**, `75 °C` de mediana / `77 °C` de máxima, `86.2 W` de média (`202.8 W` de pico), clock do SM mantido em `544 MHz` de mediana pelo controle térmico passivo do driver (começa em `~72 °C`, limite de `80 °C`; HBM2 permaneceu em `715 MHz`), VRAM estável, **`0` Xids da NVIDIA**.

---

## Strata oficial vs fork P100

Comparação de velocidade entre o **Strata oficial** (tag `v0.2.41`, commit `b931c30`, sem alterações) e o **fork P100** (build `bench-0241-404`, otimizações para Pascal `sm_60`), rodando o mesmo modelo Qwen4 `IQ2_S` (`--kv int8`, MTP spec 4) na mesma Tesla P100 16 GB com o driver NVIDIA padrão `580.196.11` a `250 W`. Velocidade em tok/s (mediana das rodadas, maior é melhor):

![Prefill: oficial × fork](docs/official-vs-fork/prefill_pt.svg)

![Decode: oficial × fork](docs/official-vs-fork/decode_pt.svg)

| Cenário | Prefill oficial | Prefill fork | Ganho | Decode oficial | Decode fork | Ganho |
|---|---:|---:|---:|---:|---:|---:|
| 16K | 662 | 940 | +42% | 88 | 115 | +31% |
| 40K | 657 | 962 | +46% | 94 | 118 | +26% |
| 223K (85%) | 504 | 888 | +76% | 80 | 114 | +43% |
| 256K | 487 | 869 | +78% | 87 | 106 | +22% |

Comparação completa, condições do teste, hashes das saídas e ressalvas: [docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md](docs/official-vs-fork/P100_OFFICIAL_VS_FORK.pt-BR.md) · dados brutos de cada rodada: [docs/official-vs-fork/results.csv](docs/official-vs-fork/results.csv).

---

## Sobre este projeto

O objetivo principal é rodar bem **Qwen4 35B A3B ISTA (`IQ3_XXS`, cache KV INT8)** em uma **Tesla P100 PCIe 16 GB** combinada com um host de `16 GB` de RAM.

Pascal (`sm_60`) não tem Tensor Cores nem `dp4a`, então os caminhos rápidos usuais de GPU não se aplicam — em vez disso, ele se destaca com **FP16 / `HFMA2`** e matemática inteira baseada em `XMAD`. Em vez de reinventar tudo do zero, este repositório reúne as melhores ideias e kernels públicos para `sm_60` da comunidade em um só lugar, mantendo **cada otimização estritamente opcional** por meio de variáveis de ambiente (com todas as chaves desligadas, o comportamento corresponde ao Strata upstream).

### Feito com colaboração de IA

Este trabalho de fusão e integração foi realizado com **Claude**, **ChatGPT**, **OpenCode** e **Antigravity** — portando patches entre versões do upstream, resolvendo conflitos, auditando diffs, corrigindo problemas de teste e portabilidade, mantendo tudo documentado e reproduzível e depois testando em uma Tesla P100 física. A porta `v0.2.41` com esses resultados está em sua própria branch, `p100-optmus-0241-special-mitnc`.

#### Modelos de IA usados

Nenhum modelo fez este trabalho sozinho. Além do mantenedor humano, estes modelos executaram tarefas neste fork e nos testes na P100 (implementação, revisão, debate, benchmarks, documentação):

| Empresa | Modelos | Trabalho principal |
|---|---|---|
| Anthropic | Claude Opus 5.5, Opus 5.6, Sonnet 5.6, Sonnet 5.5, Haiku 5.5 | coordenação, revisão de código, benchmarks, gráficos, documentação |
| OpenAI (Codex) | GPT-6.3 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna | revisões independentes, avaliação de kernels/soak, depuração CUDA, ferramentas do host |
| Google (Antigravity) | Gemini 4 Neon, Gemini 4 Hydrogen, Gemini Helium | implementação, tarefas do driver GP100, revisão, benchmarks, debate |
| xAI | Grok 4.7 | compatibilidade P100/V100, revisão do driver, testes |
| Cursor | Composer 2.5 | etapas de port, correções de revisão, debate |
| Tencent | Hy4, Hy4 Flash, Hy4.1 Flash | port 0.2.41, builds, A/B, relatórios e publicação |
| Alibaba (Qwen) | Qwen4-Max; Qwen4 35B A3B local (também via OpenRouter) | especificações, revisão, debate; testes agênticos servidos por este fork |
| DeepSeek | DeepSeek V4.1 Flash, V4 Pro | notices, documentação, auditorias, ports |
| Xiaomi | MiMo V2.6 Pro | correção GP100 DP4A / Q8 |
| Zhipu | GLM-5.3, GLM-5.4 | testes/notices, análise do upstream |

Os papéis são um resumo tirado do histórico de tarefas, não uma medida de quanto cada modelo contribuiu.

---

## Últimos resultados P100 (branch `p100-optmus-0241-special-mitnc`)

> Os gráficos, o relatório e os CSVs brutos abaixo foram medidos na branch [`p100-optmus-0241-special-mitnc`](https://github.com/wesiofilhoIF/p100-strata-optmus-X/tree/p100-optmus-0241-special-mitnc) (porta `v0.2.41`), **não** no código opcional `v0.2.35` desta branch `main`.

![Tesla P100 Consolidated Benchmark & 1-Hour Endurance Summary (EN)](https://raw.githubusercontent.com/wesiofilhoIF/p100-strata-optmus-X/p100-optmus-0241-special-mitnc/docs/media/p100-optmus-0241-final-summary.png)

![Resumo Consolidado de Benchmarks e Resistência 1h — Tesla P100 (PT-BR)](https://raw.githubusercontent.com/wesiofilhoIF/p100-strata-optmus-X/p100-optmus-0241-special-mitnc/docs/media/p100-optmus-0241-final-summary-ptbr.png)

<details open>
<summary><strong>Resumos para Leigos / Plain-Language Summaries (PT-BR & EN)</strong></summary>

![Resumo para Leigos — Tesla P100 (PT-BR)](https://raw.githubusercontent.com/wesiofilhoIF/p100-strata-optmus-X/p100-optmus-0241-special-mitnc/docs/media/p100-optmus-0241-resumo-leigos-ptbr.png)

![Plain-Language Summary — Tesla P100 (EN)](https://raw.githubusercontent.com/wesiofilhoIF/p100-strata-optmus-X/p100-optmus-0241-special-mitnc/docs/media/p100-optmus-0241-final-summary-simple.png)

</details>

Relatório completo e CSVs brutos na branch `p100-optmus-0241-special-mitnc`: [docs/P100_BENCHMARKS.md](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/P100_BENCHMARKS.md) · [p100-optmus-0241-benchmarks.csv](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/data/p100-optmus-0241-benchmarks.csv) · [p100-iq3xxs-0241-1h-agentic-turns.csv](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/data/p100-iq3xxs-0241-1h-agentic-turns.csv) · [p100-iq3xxs-0241-1h-telemetry-1hz.csv](https://github.com/wesiofilhoIF/p100-strata-optmus-X/blob/p100-optmus-0241-special-mitnc/docs/data/p100-iq3xxs-0241-1h-telemetry-1hz.csv).

---

## O que há dentro (vs. Strata upstream v0.2.35)

Todos os recursos abaixo são **desligados por padrão**:

- **Experts Pascal IQ2 / IQ3**
  - `STRATA_IQ_SM60_IMPL=xmad` com `STRATA_IQ_SM60_SMEM_GRID` e `STRATA_IQ_SM60_SMEM_SIGNS` opcionais (tabelas de consulta de codebook e sinais em memória compartilhada)
  - Backend alternativo `HFMA2` para gate/up, de `qr0n/p100-strata`, para testes A/B
- **Otimizações de prefill**
  - Perfil `STRATA_P100_PREFILL_FAST` para `sm_60`
  - `STRATA_PF_H2_SM60=1` para executar experts de prompt roteados como blocos `half2`
  - HGEMM `HFMA2` com split-K
- **Atenção e QSA**
  - Backend de decode `HFMA2` para cache KV INT8
  - Block scorers `HFMA2` para seleção QSA (prefill e decode)
- **Q8_0 e Hyper-Connections (HC)**
  - `STRATA_Q8_SM60_HFMA2` — produtos de blocos em FP16 para GEMV Q8_0
  - `STRATA_GR_Q8_SM60=12` — kernels `HFMA2` de HC com planos empacotados
- **Decodificação especulativa (MTP e DFlash2)**
  - `STRATA_MTP_HC_Q8=1` — cópias Q8_0 das projeções HC do bloco de rascunho
  - `STRATA_MTP_PENALTY=1` — rascunhos greedy com penalidade
  - Caminhos opcionais `HFMA2` / Q4 head para DFlash2
- **Extras de CPU (AVX2)**
  - Caminhos opcionais multi-token Q6 / Q8
  - `STRATA_NVFP4_AVX2_PACKED=1` para experts NVFP4 em CPU
- **Extras opcionais de `P100-Strata-Special-Kernels`**
  - **Kernels `sm_60` para NVFP4 (`type 40`)** via `STRATA_NVFP4_SM60=1` (voltados à geometria `flash_next`; não afetam Qwen4 `IQ3_XXS`)
  - **Alvo autônomo NemoChonk 95B (`strata-nemochonk-p100`)**, desligado por padrão (`-DSTRATA_BUILD_NEMOCHONK_P100=ON`). Somente CLI; `--dflash2` não está disponível nesta compilação (o código-fonte upstream não foi publicado).

---

## Compilando para `sm_60`

Requer **CUDA 12.8** (CUDA 13+ removeu o suporte a `sm_60`) e um compilador host compatível (por exemplo, `g++-14`).

Usando os presets CMake incluídos (`engine/CMakePresets.json`):

```bash
export PATH=/opt/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/opt/cuda-12.8/lib64

cd engine
cmake --preset p100-sm60
cmake --build --preset p100-sm60
ctest --preset p100-sm60
```

Para uma compilação CLI somente CPU (sem CUDA):

```bash
cd engine
cmake --preset p100-optmus-cpu
cmake --build --preset p100-optmus-cpu
ctest --preset p100-optmus-cpu
```

Flags explícitas equivalentes (se você quiser personalizar caminhos ou habilitar NemoChonk):

```bash
cmake -S engine -B build/sm60 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/opt/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCUDAToolkit_ROOT=/opt/cuda-12.8 \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_TESTS=ON

ninja -C build/sm60
```

Adicione `-DSTRATA_BUILD_NEMOCHONK_P100=ON` apenas se também quiser o alvo autônomo `strata-nemochonk-p100`.

### Matriz de paridade P100 Day-1 e CI

- **`tools/p100_parity_matrix.py`**: executa a linha de base (todas as chaves experimentais removidas) contra cada chave opcional `sm_60` individualmente, verificando desvio de saída greedy, NaN/Inf e, opcionalmente, a diferença absoluta máxima de logits com `--dump-logits` (gera relatórios JSON e Markdown).
- **`.github/workflows/optmus-ci.yml`**: substitui os workflows herdados do upstream (que miravam runners do upstream/`sm_120`) por um workflow enxuto de CLI/testes/sintaxe em CPU mais um job manual de compilação CUDA 12.8 `sm_60`.

---

## CLI nativa (`strata-optmus`) e pacote Arch Linux

Este fork inclui uma CLI nativa em C++17 (`strata-optmus`) e um wrapper do engine (`strata-optmus-engine`) que não sobrescrevem o `/usr/bin/strata` do upstream, além de complementos Bash/Fish, gerenciamento de configuração XDG, controle seguro de ciclo de vida com verificação de PID e um `PKGBUILD` para Arch Linux (`strata-optmus-git`).

```bash
# Instalação no Arch Linux
cd packaging/arch
makepkg -si

# Início rápido
strata-optmus doctor --json
strata-optmus setup --write-config
strata-optmus launch --kernel xmad --model /path/to/model.gguf --dry-run
strata-optmus launch --kernel hfma2 --model /path/to/model.gguf --context 16384 --kv int8
strata-optmus status --json
strata-optmus stop
```

Documentação completa: [`docs/CLI-OPTMUS.md`](docs/CLI-OPTMUS.md) e [`packaging/arch/README.md`](packaging/arch/README.md).

---

## Roadmap

- [x] Portar e rebasear kernels comunitários `sm_60` sobre Strata `v0.2.35`
- [x] Compilar `q4_lite` / `sm_60` com CUDA 12.8 e executar testes de CPU
- [x] Integrar o alvo opcional NemoChonk P100 e os kernels NVFP4
- [x] Limpeza de testes/UBSan nos componentes de CPU: `ctest --preset p100-optmus-cpu-san` (ASan + UBSan, UBSan não recuperável) passa 262/262 (252 executados, 10 ignorados por falta de hardware como AVX-512). Não coberto: caminhos de código de GPU, que exigem CUDA e uma Tesla P100
- [x] Varredura de sanitização de snapshot dos arquivos rastreados em `HEAD` (strings com formato de token, chaves privadas, caminhos pessoais): limpo. O histórico do git em si não foi verificado
- [ ] Decidir sobre os arquivos grandes em `docs/media` e `docs/bench-results` (licença Special-Kernels já confirmada em `p100-optmus-0241-special-mitnc`)
- [x] Chegada do hardware (Tesla P100 PCIe 16 GB): chegou e foi usada na branch v0.2.41, não no código de `main`
- [ ] Testes de paridade e corretude em GPU (cada flag opcional vs. linha de base padrão): algumas execuções de paridade greedy foram feitas na branch v0.2.41; a matriz completa não
- [ ] Benchmarks reais (prefill / decode / VRAM / RAM do host) e ajuste: os primeiros benchmarks estão na branch v0.2.41; o ajuste ainda está em aberto

---

## Créditos e licenças

Este repositório se apoia em trabalho de código aberto licenciado sob MIT:

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — engine de inferência upstream (MIT)
- **[zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels)** — kernels Pascal `sm_60`, NVFP4 e código NemoChonk P100 (MIT em `main` até `eb3d2e474`; `p100-optmus-0241-special-mitnc` também inclui código MITNC-1.0 a partir de `511a175` — consulte `notices/P100-STRATA-SPECIAL-KERNELS.txt`)
- **[qr0n/p100-strata](https://github.com/qr0n/p100-strata)** — backend `HFMA2` para gate/up na P100 (MIT — consulte `notices/QR0N-P100-STRATA.txt`)
- **Project-Neo** — otimizações adicionais de prefill `sm_60`, Q8, HC e MTP

> Nota de licença: esta branch `main` (`v0.2.35`) contém apenas as portas MIT (até `eb3d2e474`). A branch `p100-optmus-0241-special-mitnc`, que produziu estes resultados, também inclui código MIT + NO CLAUDE (`MITNC-1.0`) (a partir de `511a175`), que não é código aberto reconhecido pela OSI; consulte `notices/P100-STRATA-SPECIAL-KERNELS.txt` dessa branch.

Todos os avisos originais de copyright e licença são preservados.

> Nota: Este é um fork independente e não é afiliado nem endossado pelo Strata upstream.
