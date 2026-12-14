# Upstream

Vendored copy, not a fork.

| Item | Value |
| --- | --- |
| Repository | https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-vLLM-DGX-Spark |
| Commit | `9fa230d` — "Docs: link the upstream vLLM main port and NaN fix; mark the two vm sysctls optional" |
| Fetched | 2026-12-11 into `~/tfp/qual/recipe` |
| Vendored | 2026-12-14, working tree only (no `.git`) |
| License | MIT, Copyright (c) 2026 Tech2wild — see `LICENSE` |
| Local changes | none; only this note is added |

The recipe documents DeepSeek-V4.1-Flash-1017 on DGX Sparks (vLLM TP4 and TensorFold TP4/TP2 lanes). It is kept here because it is the reference for the Engram-on-disk approach and the CUDA-graph capture sizes; the Loom work in this repo runs on AMD Strix Halo, not GB10.
