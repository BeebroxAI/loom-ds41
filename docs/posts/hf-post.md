<!--
  Hugging Face post · BeebroxAI
  Where: huggingface.co/posts → New post (link it to Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
  Status: 1214 is NOT serving yet. Today the pair (Strix1 + Strix2) serves the 1017 EXL3
  checkpoint; 1214 is being brought up on Strix3 + Strix4 (head). Keep that framing.
  Fill before posting: the served endpoint (chat.beebrox.com assumed below).
  Style: beebrox.com — kicker in caps with · separators, one factual sentence per claim,
  bold lead-ins, numbers instead of adjectives, no exclamation marks.
-->

# DeepSeek-V4.1-Flash-1214 at 2.9 bpw: the next model we serve

`EXL3 QUANTIZATION EVALUATION · FULL 129,280-TOKEN VOCABULARY · MIT`

**DeepSeek-V4.1-Flash-1214 — EXL3 v3 (`2.9 bpw`)** is the checkpoint we are bringing up next: a high-fidelity EXL3 (`mul1`) quantization of [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), built with [ExLlamaV3](https://github.com/turboderp-org/exllamav3) `v1.7.1` and a `cal_v3.1` coherent 4K calibration — 41 shards, `2.92 bpw` average, **199 GiB of core weights in RAM**, external SSD-backed Engram tables. Mia-AiLab sized it for 2× NVIDIA DGX Spark (256 GB unified memory); we run it on AMD Strix Halo. It is not serving yet: today [chat.beebrox.com](https://chat.beebrox.com) runs the **1017** EXL3 checkpoint across Strix1 and Strix2, and that pair stays up as the reference while 1214 comes up on the new one — Strix4 as head, Strix3 as worker.

![DeepSeek-V4.1-Flash-1214 EXL3 2.9 bpw quality evaluation](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/resolve/main/assets/dsv41_1214_290_quality.png)

The claim that matters to us is fidelity to the source weights, not a leaderboard position. Teacher-forced, full-vocabulary (`129,280`) against the original FP8/MXFP4 weights, across **123 held-out multi-domain 4K conversations** — 268,575 tokens, 128,774 scored assistant tokens, `max_len=4096`, `stride=4`, zero overlap with the calibration set, external FP8 Engram tables active on every run.

| Metric | INT8 kernels | FP16 kernels |
|---|---:|---:|
| Overall KL vs source (nats) | `0.01014` | `0.00985` |
| Overall Top-1 agreement | `97.13%` | `97.14%` |
| Quant PPL (source `2.3318`) | `2.3252` (`−0.28%`) | `2.3265` (`−0.23%`) |
| Long-context KL, positions `2049–4096` | `0.00636` | `0.00614` |

What the eleven domains say:

- **Code and mathematics hold.** Code generation KL `0.00369` (`97.89%` Top-1); mathematics KL `0.00392` (`98.24%` Top-1).
- **Tool calling holds.** Parallel tool calls `99.01%` Top-1 at KL `0.00774`; single tool calls `98.73%` at `0.00820`.
- **Long context does not decay — it improves.** KL falls from `0.01950` in the first 512 tokens to `0.00636` at `2049–4096`, over 49,631 scored tokens.
- **Free chat is where the loss shows.** Multi-turn chat carries the highest KL of the eleven domains: `0.02083`, Top-1 `95.58%`. Structured work sits closer to the source than open conversation.

Two details that matter for document and image work: the vision tower (32 blocks + aligner) is **unquantized BF16**, so image input keeps full fidelity, and the DSpark MTP drafter ships at `4.0 bpw`, so speculative decoding is part of the checkpoint rather than an add-on.

**Where it runs.** Two `gfx1151` nodes, 124 GiB of GTT each, on a dedicated RoCE fabric measured on the pair at 93.7 Gb/s duplex with zero retransmissions and zero CRC errors. The port is not finished: 2.5-bit routed experts in layers 18–25 need kernels the engine does not carry yet, thirteen projections arrive as dense FP16 instead of quantized, and the official 1214 prompt encoder changed. **No 1214 speed number is claimed here, because none has been measured.** The gate is written down before the run: same-weight token parity, native performance preserved, then speculation.

Run it yourself: [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw). Compatible with stock ExLlamaV3 `v1.7.1+`, TabbyAPI and TensorFold. MIT. Point `EXL3_ENGRAM_DIR` at shards 47–48 of the base repository, so the ~189 GiB of unquantized FP8 Engram embeddings is not duplicated into the checkpoint.

**Credits.** Base model: [DeepSeek AI](https://huggingface.co/deepseek-ai). EXL3 format and engine: [turboderp](https://github.com/turboderp-org), [ExLlamaV3](https://github.com/turboderp-org/exllamav3). Quantization and evaluation: [Mia-AiLab](https://huggingface.co/Mia-AiLab).
