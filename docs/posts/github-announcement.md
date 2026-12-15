`DEEPSEEK V4.1 FLASH · EXL3 v3 · 2.9 BPW · MIT`

<!--
  GitHub · BeebroxAI
  Where: README.md of a new public repo (e.g. BeebroxAI/deepseek-v4.1-flash-1214), or the
  BeebroxAI/BeebroxAI profile README, or a pinned Discussion. Commit the diagram at
  assets/dsv41_1214_290_quality.png (copy is next to this file).
  Status: 1214 is NOT serving yet. The live pair (Strix1 + Strix2) serves the 1017 EXL3
  checkpoint; 1214 is being brought up on Strix3 + Strix4 (head). Keep that framing.
  Fill before posting: the served endpoint (chat.beebrox.com assumed).
-->

# DeepSeek-V4.1-Flash-1214 — the next model we serve

BeebroxAI is bringing up [**DeepSeek-V4.1-Flash-1214 — EXL3 v3 (`2.9 bpw`)**](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw), a high-fidelity EXL3 (`mul1`) quantization of [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) by [Mia-AiLab](https://huggingface.co/Mia-AiLab). Built with [ExLlamaV3](https://github.com/turboderp-org/exllamav3) `v1.7.1`, `mul1` codebook, `cal_v3.1` coherent variable-length 4K calibration.

**199 GiB of core weights in RAM** (`41` shards, `2.92 bpw` average), with external SSD-backed Engram tables. Mia-AiLab sized it for **2× NVIDIA DGX Spark (256 GB unified memory)**; we run it on two AMD Strix Halo nodes, tensor-parallel 2. Hosted locally: the model runs on our own servers, and what you upload stays on them.

![DeepSeek-V4.1-Flash-1214 EXL3 2.9 bpw quality evaluation](assets/dsv41_1214_290_quality.png)

## Status: staged, not serving

**1017 is what serves today:** DeepSeek-V4.1-Flash-1017 EXL3, tensor-parallel 2 across Strix2 (rank 0) and Strix1 (rank 1), DSpark on, a 1,048,576-token pool in two 524,288-token slots. That pair stays up and unchanged — it is the reference the 1214 build is compared against.

**1214 is being implemented on the new pair: Strix4 as head (rank 0, API and scheduler), Strix3 as worker (rank 1, build and conversion).** Both are MS-S1 MAX nodes — Ryzen AI Max+ 395, Radeon 8060S (`gfx1151`), 124 GiB of GTT per GPU, Fedora 45, user-space ROCm 10 / HIP 7.15, ConnectX RoCE v2 on a dedicated fabric.

The fabric is qualified, measured between the two new nodes:

| RDMA test | Strix1/2 reference | Strix3/4 measured |
|---|---:|---:|
| 64 B write latency | 2.67 µs | **2.66 µs** |
| 20 KiB write latency | 9.15 µs | 9.15 µs |
| 20 KiB duplex, queue depth 16 | 93.64 Gb/s | **93.73 Gb/s** |
| 20 MiB duplex | 91.56 Gb/s | 91.49 Gb/s |

Zero retransmissions, CRC errors, packet-sequence errors, timeouts or discards. The kernel puts a ~63 Gb/s PCIe ceiling on a single direction, so the duplex sums are the pair's real headroom, not the 100 Gb/s link rate.

**What stands between the checkpoint and the service.** 1214 is a new port, not a weight swap:

- The routed experts in layers 18–25 are coded at 2.5 bits (`K2=5`). The deployed prefill kernels carry specialized entries for 4, 6, 8, 10 and 12; `K2=5` has to be written and bound for both tile sizes, mixed with `K2=10` shared experts.
- Thirteen projections arrive as dense FP16 instead of quantized: two Engram WKV, four compressor WKV, four indexer key, three compressor gate. They are sliced for TP2 and kept FP16, not requantized.
- The DSpark Markov head renamed its tensors (`markov_w1`, `markov_w2`); the mapping is verified against a reference before it is accepted.
- The official 1214 prompt encoder changed how it separates protocol markers from literal input. The reference encoder, not the Jinja template, is authoritative.
- Both rank caches are built and byte-verified on both hosts; native is qualified before DSpark is switched on.

No 1214 throughput, long-context or memory figure is claimed on this page, because none has been measured yet. The release gate is fixed in advance: same-weight token parity, native performance preserved (a repeatable regression beyond 3% stops the promotion), then a target of 20–30% over StrixFold on the same 1214 pack.

---

## Evidence, not adjectives

Exact full-vocabulary (`129,280`) teacher-forced next-token evaluation against the original `deepseek-ai/DeepSeek-V4.1-Flash-1214` FP8/MXFP4 weights, with full external FP8 Engram tables active on all runs, across **123 held-out multi-domain 4K conversations**: 268,575 tokens, 128,774 scored assistant tokens, `max_len=4096`, `stride=4`, zero calibration overlap.

| Metric | EXL3 v3 `2.9 bpw` (INT8 default) | EXL3 v3 `2.9 bpw` (FP16 kernels) |
|---|---:|---:|
| **Overall KL vs source (nats)** | **`0.01014`** | **`0.00985`** |
| **Overall Top-1 agreement** | **`97.13%`** | **`97.14%`** |
| **Quant PPL** (source `2.3318`) | **`2.3252`** (`−0.28%`) | **`2.3265`** (`−0.23%`) |
| **Long context `pos 2049–4096` KL** | **`0.00636`** (`97.23%` Top-1) | **`0.00614`** (`97.27%` Top-1) |
| **Core weights in RAM** | **`199 GiB`** (`41` shards, `2.92 bpw`) | **`199 GiB`** (`41` shards, `2.92 bpw`) |

### Per domain

| Domain | Scored tokens | INT8 KL | FP16 KL | INT8 Top-1 | FP16 Top-1 | Quant PPL (INT8) | Drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code generation | 22,724 | `0.00369` | `0.00354` | 97.89% | 97.91% | `2.5831` | −0.03% |
| Mathematics | 25,883 | `0.00392` | `0.00383` | **98.24%** | 98.23% | `1.8894` | −0.04% |
| Parallel tool calls | 6,797 | `0.00774` | `0.00769` | **99.01%** | **99.01%** | `1.4526` | +0.31% |
| Single tool calls | 5,610 | `0.00820` | `0.00656` | 98.73% | 98.77% | `1.4696` | −0.06% |
| Agentic coding | 5,602 | `0.01270` | `0.01357` | 98.61% | 98.61% | `1.6243` | −0.17% |
| General chat | 10,943 | `0.01313` | `0.01282` | 96.03% | 96.11% | `3.0217` | −0.08% |
| Tool abstention | 18,475 | `0.01363` | `0.01287` | 95.99% | 96.03% | `2.6228` | −0.79% |
| Multi-step tools | 14,387 | `0.01495` | `0.01494` | 95.12% | 95.20% | `2.8166` | −0.96% |
| Code editing | 2,703 | `0.01532` | `0.01642` | 98.59% | 98.63% | `1.4031` | −0.12% |
| Short chat | 6,690 | `0.01667` | `0.01614` | 96.50% | 96.38% | `2.9391` | −0.62% |
| Multi-turn chat | 8,960 | `0.02083` | `0.01989` | 95.58% | 95.51% | `3.1459` | −0.25% |
| **Overall (11 domains)** | **128,774** | **`0.01014`** | **`0.00985`** | **`97.13%`** | **`97.14%`** | **`2.3252`** | **−0.28%** |

### Position buckets: sparse attention and long context

| Token position | Scored tokens | INT8 KL | FP16 KL | INT8 Top-1 | FP16 Top-1 | PPL drift (INT8) |
|---|---:|---:|---:|---:|---:|---:|
| `1–512` | 17,389 | `0.01950` | `0.01900` | 96.26% | 96.30% | −0.32% |
| `513–2,048` | 61,754 | `0.01052` | `0.01026` | 97.29% | 97.28% | −0.20% |
| **`2,049–4,096`** | **49,631** | **`0.00636`** | **`0.00614`** | **97.23%** | **97.27%** | **−0.38%** |

Fidelity improves with depth instead of decaying. Perplexity sits *below* the source on every domain but one, which is what a `−0.28%` overall drift means in practice.

---

## Architecture and bitrate recipe (`2.92 bpw` average, 199 GiB / 41 shards)

| Component | Bitrate | Codebook / format |
|---|---:|---|
| Routed MoE experts (layers `0–17`, `26–39`; `32` layers) | **`3.0 bpw`** | EXL3 `mul1` |
| Routed MoE experts (layers `18–25`; `8` middle layers) | **`2.5 bpw`** | EXL3 `mul1` (zero `2.0 bpw`) |
| Dense MLA attention (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`) | **`5.0 bpw`** | EXL3 `mul1` (CUDA-graph + INT8 ready) |
| Shared experts | **`5.0 bpw`** | EXL3 `mul1` |
| Sensitive sparse indexers (`indexer.wq_b`) & `lm_head` | **`6.0 bpw`** | EXL3 `mul1` |
| DSpark MTP drafter (`3` layers) | **`4.0 bpw`** | EXL3 `mul1` |
| Vision tower (`32` blocks + aligner) | **`16.0 bpw`** | unquantized BF16 |
| Engram tables (`layers.1`, `layers.14`) | external FP8 | shards `47–48` of the base repository |

The vision tower is not quantized: image input keeps the source bits. The drafter is inside the checkpoint, so speculative decoding is a property of the release, not an add-on.

## Calibration (`cal_v3.1`, coherent variable-length 4K)

- **Shape:** `283 × 4096` — 452,299 valid tokens, no cross-conversation packing, `max BOS/row == 1`.
- **Formatting:** rendered with `1214`'s native `encoding/encoding.py` and `tokenize_prompt()` across `chat` and `thinking` (`effort=50` and `effort=100`), including **148 DSML tool blocks** (with parallel calls), **173 non-empty `<think>` spans** (83.9K thinking tokens), **16 SWE trajectories**, `repo_prompts`, `CommitPackFT`, and **70 sequences longer than 2048 tokens** (112.4K sparse-context tokens).
- **Hessians:** MoE affinity-weighted (`-mae 0.01 -mar 262144 --out_scales auto`); `47,887/47,887` `.mul1` markers verified, `0` non-finite errors, `0` Viterbi retries, `0` main-model fallbacks.

The calibration set is the workload: tool calls, thinking traces, long context. The held-out evaluation set does not overlap it.

---

## Engram tables: external, by design

Shards **47** and **48** of [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors`) are kept external (`EXL3_SKIP_ENGRAM_COPY=1`) rather than duplicated, which avoids copying ~189 GiB of unquantized FP8 Engram embeddings. Point the runtime at those two original shards on SSD (`mmap`):

```bash
export EXL3_ENGRAM_DIR=/models/dsv41-1214-engram     # or set engram_table_dir
# or symlink the two shards next to the EXL3 checkpoint
```

## Running it

Compatible with stock [ExLlamaV3](https://github.com/turboderp-org/exllamav3) `v1.7.1+`, [TabbyAPI](https://github.com/theroyallab/tabbyAPI) and TensorFold (the 2× DGX Spark DeepSeek-V4.1-Flash recipe with DSpark and Vision enabled).

```bash
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir ./dsv41-1214-exl3
```

Sampling follows the base model's recommendation: `temperature 1.0`, `top_p 1.0`, `max_tokens ≥ 256K` against the 1M-token context window ([source](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).

## About the base model

[`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) is an upgraded release building on DeepSeek-V4.1-Flash and DeepSeek-V4.1-Flash-1017, MIT-licensed, image-text-to-text, 1M-token context. DeepSeek reports Terminal-Bench 4.1 at 61.1, SWE-sweep at 13.1 and THU-ResearchMath at 65.7, and notes that versus 1017 it keeps total output length comparable while using parallel tool calling to cut round trips and end-to-end task time. Figures are DeepSeek's own; see the base model card.

## License and credits

- Checkpoint and quantization: MIT — [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
- Base model: [DeepSeek AI](https://huggingface.co/deepseek-ai) — [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- EXL3 format and engine: [turboderp](https://github.com/turboderp-org) — [ExLlamaV3](https://github.com/turboderp-org/exllamav3)
- Quantization and evaluation: [Mia-AiLab](https://huggingface.co/Mia-AiLab)
- Published by BeebroxAI · ISO 13485:2016 certified (SIQ M-194) · <info@beebrox.com>

All quality figures on this page are quoted from the Mia-AiLab model card; the diagram is theirs.
