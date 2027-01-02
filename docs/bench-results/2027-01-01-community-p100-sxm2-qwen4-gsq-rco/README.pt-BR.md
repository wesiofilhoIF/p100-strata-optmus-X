# Benchmark da comunidade em NVIDIA Tesla P100-SXM2 16GB: Qwen4-35B-A3B GSQ-RCO IQ3_XXS, build oficial x fork

Teste da comunidade relatado por Gabriel (SoccerFire), executado em 2027-01-01: sete rodadas do protocolo padrão
em draft (`strata bench run`, track `custom`) comparando o build oficial do Strata com um fork em uma Tesla
P100-SXM2-16GB, com `Qwen4-35B-A3B` GSQ-RCO `IQ3_XXS` preparado como trunk view de 40 blocos. As sete rodadas foram
mantidas como entregues: 4 oficiais e 3 do fork, mas duas das oficiais estão ambas rotuladas "oficial, rodada 1"
(`1-oficial` e `1-oficial-validacao`); **o mantenedor do fork decidiu que `1-oficial` vale como rodada 1**, e
`1-oficial-validacao` fica mantida no repositório, fora do agregado oficial. Esses testes usam o perfil do protocolo
draft para Qwen3.8-Flash-Next com um modelo Qwen4, portanto são um workload fixo com thinking ligado, **não são
resultados padrão** (mesma situação dos demais testes comunitários com Qwen4).

## Hardware e software (todas as sete rodadas, idêntico)

- GPU: 1x Tesla P100-SXM2-16GB, 16 GB de VRAM dedicada, power limit 300 W. Consumo, temperatura e velocidade PCIe:
  não informado (não registrados pelo runner).
- CPU: AMD Ryzen 5 4600G with Radeon Graphics. RAM: 49.842.315.264 bytes (~46,4 GiB). Armazenamento: KINGSTON
  SA400S37960G, SSD SATA.
- SO: Linux Mint 22.3, kernel 7.0.0-56-generic. Driver da GPU: 580.196.11. CUDA: 13.0.
- Strata: engine 0.1.93, build de fonte. Todos os `results.json` registram `strata_commit`
  `b931c30634583e5db46bb8ef95433b13d588c249` — **inclusive nas três rodadas do fork** (confirmado; ver a nota sobre
  os commits abaixo). Opções de build: não informado.
- Cargas de fundo: não inspecionadas e nenhuma declarada (`background_workloads: null`).
- VRAM do engine, tempo de carga do modelo, flags de partida do servidor além do registro do protocolo, configurações
  de KV cache e expert cache: não informado (o servidor reporta `null` nesses campos).

## Modelo

- `qwen4-35b-a3b-gsq-rco-iq3_xxs`: Qwen4-35B-A3B, GSQ-RCO `IQ3_XXS`, como o arquivo preparado
  `trunk40-GSQ-RCO-IQ3_XXS.gguf`, sha256 `9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b`. É o mesmo
  sha256 do trunk view IQ3_XXS do [report comunitário do R9700 de 2026-12-06](../2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco/README.md),
  que o identifica como o IQ3_XXS GSQ-RCO do ISTA-DASLab dividido no trunk view de 40 blocos.
- Revisão do repositório: não fixada (não informada pelo runner).

## Condições

- Runner: `strata bench run --url http://127.0.0.1:8097 --track custom --track-notes "oficial/fork, rodada N"`,
  protocolo draft `strata-qwen38-thinking-v1-draft.1` (perfil `qwen3.8-flash-next-thinking`). O runner não iniciou o
  engine e não enviou API key.
- Amostragem: temperature 1.0, top_p 0.95, top_k 20, min_p 0; thinking ligado (`enable_thinking`,
  `preserve_thinking`), esforço de raciocínio `xhigh`; contexto 32.768 tokens; 1 slot do servidor.
- Workload: 1 warm-up + 3 x (short, 4K, 16K) de requests de performance, mais as 12 checagens de sanidade. Os 9
  requests de performance atingiram o teto de tokens ainda raciocinando (marcados truncados), então não há tempos de
  primeira resposta (`first_answer_s` indisponível em todos os requests de performance).
- Rodadas em ordem de início (UTC, 2027-01-01): `1-oficial-validacao` 08:19, `1-oficial` 15:46, `2-fork` 15:53,
  `3-fork` 15:58, `4-oficial` 16:02, `5-oficial` 16:09, `6-fork` 16:15. Durações: 237–251 s nas oficiais, 168–174 s
  nas do fork.

## Resultados por rodada (medianas de 3 requests cada)

| Rodada | Track notes | Início (UTC) | Duração s | Decode short tok/s | Prompt 4K tok/s | Decode 4K tok/s | Prompt 16K tok/s | Decode 16K tok/s | Sanidade |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1-oficial` | oficial, rodada 1 | 15:46:55 | 238,3 | 72,7 | 668,5 | 65,7 | 682,2 | 67,2 | 10/12 |
| `1-oficial-validacao` † | oficial, rodada 1 | 08:19:21 | 251,5 | 62,4 | 670,3 | 63,6 | 683,5 | 59,3 | 10/12 |
| `2-fork` | fork, rodada 2 | 15:53:14 | 167,7 | 93,3 | 965,2 | 98,1 | 1006,4 | 95,7 | 10/12 |
| `3-fork` | fork, rodada 3 | 15:58:04 | 168,5 | 92,9 | 960,7 | 99,0 | 1004,7 | 92,6 | 10/12 |
| `4-oficial` | oficial, rodada 4 | 16:02:55 | 237,9 | 72,9 | 669,2 | 66,6 | 682,0 | 67,4 | 10/12 |
| `5-oficial` | oficial, rodada 5 | 16:09:13 | 237,3 | 73,2 | 669,0 | 66,6 | 681,9 | 67,7 | 10/12 |
| `6-fork` | fork, rodada 6 | 16:15:31 | 174,3 | 93,2 | 965,8 | 99,4 | 1007,6 | 93,0 | 10/12 |

† `1-oficial-validacao`: mantida no repositório, fora do agregado, por decisão do mantenedor do fork.

**Rodada 1 decidida**: `1-oficial` e `1-oficial-validacao` estão ambas com "oficial, rodada 1" nos `track_notes`.
Nenhuma foi descartada; o mantenedor do fork decidiu que `1-oficial` vale como rodada 1, e `1-oficial-validacao` fica
mantida no repositório, mas fora do agregado. A diferença entre elas: a leitura de prompt é praticamente a mesma
(4K 670,3 vs 668,5; 16K 683,5 vs 682,2 tok/s), mas o decode é mais lento em `1-oficial-validacao` (short 62,4 vs
72,7; 4K 63,6 vs 65,7; 16K 59,3 vs 67,2 tok/s; duração 251,5 vs 238,3 s). As duas rodadas são ~7,5 h apartadas
(08:19 vs 15:46 UTC); a causa da diferença de decode não está nos arquivos (não informado).

## Agregado: oficial x fork

Método de agregação, aplicado às medianas por rodada de cada `results.json`: o valor agregado é a **mediana das
medianas das rodadas** e o mín–máx é o **intervalo entre as medianas das rodadas** (não entre os requests
individuais). O agregado oficial usa `1-oficial` (rodada 1, por decisão do mantenedor do fork), `4-oficial` e
`5-oficial`; `1-oficial-validacao` fica mantida no repositório, fora do agregado. O agregado do fork usa `2-fork`,
`3-fork`, `6-fork`.

| Métrica | Oficial (1-oficial + 4 + 5) | Fork (2 + 3 + 6) | Fork / oficial |
| --- | --- | --- | ---: |
| Prompt short tok/s | 104,9 (103,2–106,6) | 126,1 (121,3–126,7) | 1,20x |
| Decode short tok/s | 72,9 (72,7–73,2) | 93,2 (92,9–93,3) | 1,28x |
| TTFT short s | 0,48 (0,47–0,49) | 0,40 (0,40–0,41) | 0,82x |
| Prompt 4K tok/s | 669,0 (668,5–669,2) | 965,2 (960,7–965,8) | 1,44x |
| Decode 4K tok/s | 66,6 (65,7–66,6) | 99,0 (98,1–99,4) | 1,49x |
| TTFT 4K s | 6,10 (6,10–6,11) | 4,23 (4,23–4,25) | 0,69x |
| Prompt 16K tok/s | 682,0 (681,9–682,2) | 1006,4 (1004,7–1007,6) | 1,48x |
| Decode 16K tok/s | 67,4 (67,2–67,7) | 93,0 (92,6–95,7) | 1,38x |
| TTFT 16K s | 24,02 (24,02–24,02) | 16,28 (16,26–16,31) | 0,68x |

O fork é mais rápido em toda métrica de velocidade em todas as rodadas: 20% (prompt short), 28% (decode short),
44–49% (4K) e 38–48% (prompt/decode 16K), e 18–32% mais rápido no TTFT.

## Acerto (checagens de sanidade)

Todas as sete rodadas: 10/12 (instruction 3/4, retrieval 3/4, tool call 4/4). As checagens que falharam e suas
respostas, lidas de `outputs.jsonl` contra os valores esperados do protocolo:

- **I2** (falha em todas as 7 rodadas): esperado JSON `[-4, 1, 2, 9]`; a resposta é o mesmo array dentro de um fence
  ```` ```json ````. Valor correto, falha de formatação.
- **R3** (falha nas 4 rodadas oficiais): esperado texto `DELTA-906`; a resposta é `**DELTA-906**` (marcadores de
  negrito). Valor correto, falha de formatação. R3 passa nas três rodadas do fork.
- **R4** (falha nas 3 rodadas do fork): esperado JSON `{"north": "N-124", "south": "S-875"}`; a resposta é o mesmo
  objeto dentro de um fence ```` ```json ````. Valor correto, falha de formatação. R4 passa nas quatro rodadas
  oficiais.

A checagem de JSON estrito do protocolo rejeita fences e a checagem de texto rejeita marcadores de negrito, então
cada falha é exatamente uma diferença de formatação Markdown com o valor certo — a alegação do autor do teste de que
as falhas são formatação (negrito ou bloco de código) com valores certos está **confirmada para todas as falhas**
(I2 em todas as rodadas, R3 nas rodadas oficiais, R4 nas rodadas do fork). Nenhuma checagem falhou por valor errado.

## Nota sobre os commits (ler antes de comparar as rodadas)

- Todos os `results.json`, **inclusive as três rodadas do fork**, registram `strata_commit`
  `b931c30634583e5db46bb8ef95433b13d588c249` (engine 0.1.93); `protocol.git_commit` e `runner_commit` são os mesmos
  em todas as rodadas. Confirmado nos arquivos: o commit registrado não distingue o build do fork.
- O commit real do fork, `d4753b5`, é informação fornecida pelo autor do teste e **não é verificada pelos arquivos
  do teste**. (Os dois commits existem no histórico git deste repositório — `d4753b57a` é descendente de `b931c306` —
  mas nada nos arquivos entregues liga as rodadas do fork a `d4753b5`.)

## Arquivos

Cada pasta de rodada mantém a saída do runner sem alteração: `<rodada>/results.json` e `<rodada>/outputs.jsonl`
(cópias byte-idênticas dos arquivos do tester; uma passada de sanitização não achou nada para remover — os caminhos
da origem já usam o placeholder `<user>` e o único IP é o loopback `127.0.0.1` no comando da rodada, mantido como em
outros reports comunitários). Todos os números acima foram recalculados a partir destes arquivos; scripts de
comparação numérica não acharam diferença entre originais e cópias.
