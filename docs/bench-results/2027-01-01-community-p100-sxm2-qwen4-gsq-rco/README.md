# Community benchmark on NVIDIA Tesla P100-SXM2 16GB: Qwen4-35B-A3B GSQ-RCO IQ3_XXS, official build vs fork

Community test reported by Gabriel (SoccerFire), run on 2027-01-01: seven runs of the draft standard protocol
(`strata bench run`, track `custom`) comparing the official Strata build with a fork on one Tesla P100-SXM2-16GB, with
`Qwen4-35B-A3B` GSQ-RCO `IQ3_XXS` prepared as a 40-block trunk view. Seven rounds were kept as delivered: 4 official and
3 fork, but two of the official runs are both labeled "oficial, rodada 1" (`1-oficial` and `1-oficial-validacao`);
**the fork maintainer decided that `1-oficial` counts as rodada 1**, and `1-oficial-validacao` is kept in the
repository but outside the official aggregate. These runs use the draft protocol profile for Qwen3.8-Flash-Next
with a Qwen4 model, so they are a fixed thinking-on workload, **not standard results** (same situation as the
other Qwen4 community runs).

## Hardware and software (all seven rounds, identical)

- GPU: 1x Tesla P100-SXM2-16GB, 16 GB dedicated VRAM, power limit 300 W. Power draw, temperature and PCIe speed: not
  reported (not recorded by the runner).
- CPU: AMD Ryzen 5 4600G with Radeon Graphics. RAM: 49,842,315,264 bytes (~46.4 GiB). Storage: KINGSTON SA400S37960G,
  SATA SSD.
- OS: Linux Mint 22.3, kernel 7.0.0-56-generic. GPU driver: 580.196.11. CUDA runtime: 13.0.
- Strata: engine 0.1.93, source build. Every round's `results.json` records `strata_commit`
  `b931c30634583e5db46bb8ef95433b13d588c249` — **including the three fork rounds** (confirmed; see the commit note
  below). Build options: not reported.
- Background workloads: not inspected and none declared (`background_workloads: null`).
- Engine VRAM, model load time, server start flags beyond the protocol record, KV cache and expert cache settings:
  not reported (the server reports `null` for these fields).

## Model

- `qwen4-35b-a3b-gsq-rco-iq3_xxs`: Qwen4-35B-A3B, GSQ-RCO `IQ3_XXS`, as the prepared file
  `trunk40-GSQ-RCO-IQ3_XXS.gguf`, sha256 `9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b`. This is
  the same trunk-view sha256 as the IQ3_XXS file of the
  [2026-12-06 R9700 community report](../2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco/README.md), which
  identifies it as ISTA-DASLab's GSQ-RCO IQ3_XXS split into the 40-block trunk view.
- Repository revision: not pinned (not reported by the runner).

## Conditions

- Runner: `strata bench run --url http://127.0.0.1:8097 --track custom --track-notes "oficial/fork, rodada N"`, the
  draft protocol `strata-qwen38-thinking-v1-draft.1` (profile `qwen3.8-flash-next-thinking`). The runner did not start
  the engine and sent no API key.
- Sampling: temperature 1.0, top_p 0.95, top_k 20, min_p 0; thinking on (`enable_thinking`, `preserve_thinking`),
  reasoning effort `xhigh`; context 32,768 tokens; 1 server slot.
- Workload: 1 warm-up + 3 x (short, 4K, 16K) performance requests, plus the 12 sanity checks. All 9 performance
  requests reached the output cap while still reasoning (marked truncated), so there are no first-answer times
  (`first_answer_s` unavailable for every performance request).
- Rounds in start-time order (UTC, 2027-01-01): `1-oficial-validacao` 08:19, `1-oficial` 15:46, `2-fork` 15:53,
  `3-fork` 15:58, `4-oficial` 16:02, `5-oficial` 16:09, `6-fork` 16:15. Run times: 237–251 s official, 168–174 s fork.

## Per-round results (medians of 3 requests each)

| Round | Track notes | Start (UTC) | Run time s | Short decode tok/s | 4K prompt tok/s | 4K decode tok/s | 16K prompt tok/s | 16K decode tok/s | Sanity |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1-oficial` | oficial, rodada 1 | 15:46:55 | 238.3 | 72.7 | 668.5 | 65.7 | 682.2 | 67.2 | 10/12 |
| `1-oficial-validacao` † | oficial, rodada 1 | 08:19:21 | 251.5 | 62.4 | 670.3 | 63.6 | 683.5 | 59.3 | 10/12 |
| `2-fork` | fork, rodada 2 | 15:53:14 | 167.7 | 93.3 | 965.2 | 98.1 | 1006.4 | 95.7 | 10/12 |
| `3-fork` | fork, rodada 3 | 15:58:04 | 168.5 | 92.9 | 960.7 | 99.0 | 1004.7 | 92.6 | 10/12 |
| `4-oficial` | oficial, rodada 4 | 16:02:55 | 237.9 | 72.9 | 669.2 | 66.6 | 682.0 | 67.4 | 10/12 |
| `5-oficial` | oficial, rodada 5 | 16:09:13 | 237.3 | 73.2 | 669.0 | 66.6 | 681.9 | 67.7 | 10/12 |
| `6-fork` | fork, rodada 6 | 16:15:31 | 174.3 | 93.2 | 965.8 | 99.4 | 1007.6 | 93.0 | 10/12 |

† `1-oficial-validacao`: kept in the repository, outside the aggregate, by the fork maintainer's decision.

**Rodada 1 is settled**: `1-oficial` and `1-oficial-validacao` are both labeled "oficial, rodada 1" in their
`track_notes`. Neither was discarded; the fork maintainer decided that `1-oficial` counts as rodada 1, and
`1-oficial-validacao` stays in the repository but outside the aggregate. Their difference: prompt reading is
essentially the same (4K 670.3 vs 668.5, 16K 683.5 vs 682.2 tok/s), but decode is slower in `1-oficial-validacao`
(short 62.4 vs 72.7, 4K 63.6 vs 65.7, 16K 59.3 vs 67.2 tok/s; run time 251.5 vs 238.3 s). The two runs are ~7.5 h
apart (08:19 vs 15:46 UTC); the cause of the decode gap is not recorded in the files (not reported).

## Aggregate: official vs fork

Aggregation method, applied to the per-round medians from each `results.json`: the aggregate value is the **median of
the round medians**, and the min–max is the **range of the round medians** (not of the individual requests). The
official aggregate uses `1-oficial` (rodada 1, by the fork maintainer's decision), `4-oficial` and `5-oficial`;
`1-oficial-validacao` is kept in the repository but outside the aggregate. The fork aggregate uses `2-fork`, `3-fork`,
`6-fork`.

| Metric | Official (1-oficial + 4 + 5) | Fork (2 + 3 + 6) | Fork / official |
| --- | --- | --- | ---: |
| Short prompt tok/s | 104.9 (103.2–106.6) | 126.1 (121.3–126.7) | 1.20x |
| Short decode tok/s | 72.9 (72.7–73.2) | 93.2 (92.9–93.3) | 1.28x |
| Short TTFT s | 0.48 (0.47–0.49) | 0.40 (0.40–0.41) | 0.82x |
| 4K prompt tok/s | 669.0 (668.5–669.2) | 965.2 (960.7–965.8) | 1.44x |
| 4K decode tok/s | 66.6 (65.7–66.6) | 99.0 (98.1–99.4) | 1.49x |
| 4K TTFT s | 6.10 (6.10–6.11) | 4.23 (4.23–4.25) | 0.69x |
| 16K prompt tok/s | 682.0 (681.9–682.2) | 1006.4 (1004.7–1007.6) | 1.48x |
| 16K decode tok/s | 67.4 (67.2–67.7) | 93.0 (92.6–95.7) | 1.38x |
| 16K TTFT s | 24.02 (24.02–24.02) | 16.28 (16.26–16.31) | 0.68x |

The fork is faster on every speed metric in every round, by 20% (short prompt), 28% (short decode), 44–49% (4K) and
38–48% (16K prompt/decode), and 18–32% faster on TTFT.

## Accuracy (sanity checks)

All seven rounds: 10/12 (instruction 3/4, retrieval 3/4, tool call 4/4). The failed checks and their answers, read
from `outputs.jsonl` against the protocol's expected values:

- **I2** (fails in all 7 rounds): expected JSON `[-4, 1, 2, 9]`; the answer is the same array wrapped in a
  ```` ```json ```` code fence. Correct value, formatting failure.
- **R3** (fails in the 4 official rounds): expected text `DELTA-906`; the answer is `**DELTA-906**` (bold markers).
  Correct value, formatting failure. R3 passes in all three fork rounds.
- **R4** (fails in the 3 fork rounds): expected JSON `{"north": "N-124", "south": "S-875"}`; the answer is the same
  object wrapped in a ```` ```json ```` code fence. Correct value, formatting failure. R4 passes in all four official
  rounds.

The protocol's strict JSON check rejects fences and the text check rejects bold markers, so each failure is exactly a
Markdown formatting difference with the right value — the test author's claim that the failures are formatting
(bold or code block) with correct values is **confirmed for every failure** (I2 in all rounds, R3 in the official
rounds, R4 in the fork rounds). No check failed on a wrong value.

## Commit note (read before comparing the rounds)

- Every `results.json`, **including the three fork rounds**, records `strata_commit`
  `b931c30634583e5db46bb8ef95433b13d588c249` (engine 0.1.93); `protocol.git_commit` and `runner_commit` are the same
  in all rounds. Confirmed in the files: the recorded commit does not distinguish the fork build.
- The fork's actual commit `d4753b5` is information supplied by the test author and is **not verified by the test
  files**. (Both commits exist in this repository's git history — `d4753b57a` is a descendant of `b931c306` — but
  nothing in the delivered files ties the fork rounds to `d4753b5`.)

## Files

Each round folder keeps the runner's own output unchanged: `<round>/results.json` and `<round>/outputs.jsonl`
(byte-identical copies of the tester's files; a sanitization pass found nothing to remove — the source paths already
use the `<user>` placeholder and the only IP is the loopback `127.0.0.1` in the run command, kept as in other
community reports). All numbers above were recomputed from these files; numeric comparison scripts found no
difference between originals and copies.
