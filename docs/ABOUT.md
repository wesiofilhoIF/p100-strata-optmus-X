[![Português (BR)](https://img.shields.io/badge/lang-Portugu%C3%AAs--BR-green)](ABOUT.pt-BR.md)

[← Back to the README](../README.md)
# About this project

The main goal is to run **Qwen4 35B A3B GSQ-RCO (`IQ3_XXS` and `IQ2_S`, INT8/Q4_0 KV cache)** at full speed on a **Tesla P100 PCIe 16 GB** paired with a 16 GB RAM host.

Pascal (`sm_60`) lacks Tensor Cores and `dp4a`, so the usual GPU fast paths don't apply — instead, it shines with **FP16 / `HFMA2`** and `XMAD`-based integer math. This fork merges the best publicly available `sm_60` kernels and VRAM-compaction improvements into one codebase, enabled automatically on Pascal GP100 (`sm_60`) cards via `nv_defaults.cpp` while remaining switch-overridable (`STRATA_SM60_PERF=0` disables the main GP100 perf table while keeping the 2 NVFP4 switches; `STRATA_DEFAULTS=026` keeps 7 baseline + 2 NVFP4 switches; any individual switch can be overridden with `=0`).

### Built with AI collaboration

This merge and integration effort was put together using **Claude**, **ChatGPT**, **OpenCode**, and **Antigravity** — porting patches across upstream versions, resolving conflicts, auditing diffs, fixing test/portability issues, and validating benchmarks on physical Tesla P100 hardware.

#### AI models used

No single model did this work. Besides the human maintainer, these models ran tasks on this fork and on the P100 testing around it (implementation, review, debate, benchmarks, documentation):

| Vendor | Models | Main work |
|---|---|---|
| Anthropic | Claude Opus 5.5, Opus 5.6, Sonnet 5.6, Sonnet 5.5, Haiku 5.5 | coordination, code review, benchmarks, charts, docs |
| OpenAI (Codex) | GPT-6.3 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna | independent reviews, kernel/soak evaluation, CUDA debugging, host tooling |
| Google (Antigravity) | Gemini 4 Neon, Gemini 4 Hydrogen, Gemini Helium | implementation, GP100 driver tasks, review, benchmarks, debate |
| xAI | Grok 4.7 | P100/V100 compatibility, driver review, tests |
| Cursor | Composer 2.5 | porting steps, review fixes, debate |
| Tencent | Hy4, Hy4 Flash, Hy4.1 Flash | 0.2.41 port, builds, A/B runs, reports and publishing |
| Alibaba (Qwen) | Qwen4-Max; local Qwen4 35B A3B (also via OpenRouter) | specs, review, debate; agentic tests served by this fork |
| DeepSeek | DeepSeek V4.1 Flash, V4 Pro | notices, docs, audits, ports |
| Xiaomi | MiMo V2.6 Pro | GP100 DP4A / Q8 fix |
| Zhipu | GLM-5.3, GLM-5.4 | test/notice updates, upstream analysis |

Roles are a summary taken from the task history, not a measure of how much each model contributed.
