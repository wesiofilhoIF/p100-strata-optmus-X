[![English](https://img.shields.io/badge/lang-English-blue)](ABOUT.md)

[← Voltar ao README](../README.pt-BR.md)
# Sobre este projeto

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
