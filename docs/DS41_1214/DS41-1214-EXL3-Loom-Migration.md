# DeepSeek V4.1 Flash 1214 EXL3 → Loom on Strix1 and Strix2

**Decision: port 1214 alongside 1017, then switch only after qualification.** The text architecture matches, but the checkpoint is not a drop-in replacement. The current loader expects quantized weights where 1214 supplies FP16 matrices, and the deployed fast prefill path lacks 2.5-bit expert kernels. Keep the 1017 deployment intact for rollback.

**Evidence boundary:** The comparison covers both complete safetensors header inventories, upstream configurations and reference code, selected tensor contents, the deployed HIP kit and earlier Loom 1017 measurements. **No 1214 model throughput, long-context performance or memory peak was measured.** The estimates below describe weight payloads, not observed bandwidth or speed.

## 1. Deployment and source identity

At assessment time, `dsv41-loom` was healthy in [BeebroxAIDash](http://192.168.88.235:5555), with Strix2 as rank 0 and Strix1 as rank 1 over RoCE. The text-only service had DSpark enabled and a 1,048,576-token pool split into two 524,288-token slots, with 524,270 usable tokens reported per slot. The longest populated context in the cited 1017 runs was 65,539 tokens at concurrency one. Slot allocation is not evidence of throughput at 512K.

The active OMP download session reported a chained transfer on Strix2. At the last inspection, 22 of 41 core shards were finalized, the directory occupied 119 GiB including partial files, and 686 GiB of disk space remained. The two official Engram shards were queued after the core download. Transfer to Strix1 had not started. These are historical observations, not live progress indicators.

| Artifact | Revision and location |
|---|---|
| Served 1017 EXL3 | [LibertAIDAI · `c178a012`](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/tree/c178a01284fc5c0e859d8668cffaac81ca8f4042) · `~/models/tf-port/inputs-tp2-c178a012/` |
| Incoming 1214 EXL3 v3 | [Mia-AiLab · `8aa45ea4`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/8aa45ea4118eefed38765e226634c1ea4e34279a) · Strix2 `~/models/ds1214-exl3-v3-2.9bpw/` |
| Required 1214 FP8 Engram tables | [DeepSeek · `1589ebaa`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) · Strix2 `~/models/ds1214-engram/` |
| Proposed 1214 TP2 bundle | `~/models/tf-port/inputs-tp2-8aa45ea4/` on both hosts, each with its own rank cache |

### Engram integrity check

The Mia pack excludes these files. The 1017 files have identical lengths but different hashes. **Do not reuse them or accept a size-only check.** Verify the downloaded bytes against the [pinned upstream file metadata](https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214/revision/1589ebaad349c28fa53ee02584ff0b48c1728522?blobs=true), especially because the chained job was configured to follow `main`.

| Filename | Bytes | Expected 1214 SHA-256 |
|---|---:|---|
| `model-00047-of-00048.safetensors` | 101,535,150,936 | `d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf` |
| `model-00048-of-00048.safetensors` | 101,537,926,640 | `56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead` |

Together these occupy 189.13 GiB on disk. They are separate from the dense Engram WKV projections in the core pack. Mapped file size is not resident GPU memory.

## 2. Architecture and checkpoint differences

The full `text_config` matches. The official `inference/model.py`, `inference/engram.py` and `inference/convert.py` files also matched between the two upstream releases. The different EXL3 packers, however, chose different precisions, names and representations.

| Unchanged feature | Both releases |
|---|---|
| Transformer | 40 layers, hidden width 5,120 |
| MoE | 384 routed experts, top 6 plus 1 shared, intermediate width 2,304 |
| Attention | Same KV source layers and compression ratios, sparse index top-k 512 |
| Maximum positions | 1,048,576 |
| Vocabulary | 129,280; same `tokenizer.json` |
| DSpark | 3 layers, block size 5, 128 experts, top 3, taps 37/38/39, Markov rank 256 |

| Core checkpoint property | 1017 | 1214 |
|---|---:|---:|
| EXL3 version | 1.6.2 | 1.7.1 |
| Reported average bits per weight | 2.90 | 2.92 |
| Calibration sequences × length | 250 × 2,048 | 283 × 4,096 |
| Output scaling mode | `always` | `auto` |
| Safetensors files, total size | 196.27 GiB | 198.25 GiB |
| Indexed tensors | 192,495 | 192,457 |
| Main attention | Mostly 5-bit | 5-bit |
| Routed experts | 2-bit layers 18–22; otherwise 3-bit | 2.5-bit layers 18–25; otherwise 3-bit |
| Shared experts | 4/5-bit | 5-bit |
| Indexer query / key | 5-bit / 8-bit | 6-bit / FP16 |
| Engram WKV | 4/5-bit | FP16 |
| Compressor WKV and gate | 5-bit | FP16 |
| DSpark attention, shared experts and main projection | 6-bit | 4-bit |
| DSpark routed experts | 4-bit | 4-bit |
| Vocabulary head | 6-bit | 6-bit |

### Packed projection inventory

`K2` is twice the bit width. Counts below are EXL3 trellis entries across the whole pack, not counts of experts or individual parameters. Dense matrices do not appear in this table.

| Bits | K2 | 1017 | 1214 |
|---:|---:|---:|---:|
| 2 | 4 | 5,760 | 0 |
| 2.5 | 5 | 0 | 9,216 |
| 3 | 6 | 40,320 | 36,864 |
| 4 | 8 | 1,209 | 1,198 |
| 5 | 10 | 558 | 600 |
| 6 | 12 | 49 | 9 |
| 8 | 16 | 4 | 0 |

### Loader compatibility

The index comparison found 57 keys unique to 1017 and 19 unique to 1214. Account for each difference explicitly rather than loosening inventory validation.

- **13 dense FP16 replacements:** two Engram WKV matrices at layers 1 and 14, four compressor WKV and four indexer key matrices at layers 2, 8, 14 and 20, and three compressor gate matrices at layers 2, 8 and 14. The existing dense path targets BF16 `wo_b` and shared `w2`; it is not sufficient. Preserve FP16 values and TP2 slicing without requantization.
- **Engram Q/K:** four source tensors changed from F32 to BF16. Preserve the expected arithmetic when widening them for the runtime.
- **DSpark Markov head:** `embed.weight` and `head.weight` became `markov_w1.weight` and `markov_w2.weight`. Shapes and dtypes suggest the mapping in that order. Verify embedding lookup, logits and confidence against a 1214 reference before accepting it.
- **Routing biases:** three `mtp.*.ffn.gate.bias_vl` tensors are absent. Distinguish these image-related tensors from the normal text routing biases. This assessment covers text serving only.
- **Compressor APE:** all four new tensors were inspected directly. Every element was zero. Validate this invariant at conversion; reject unexpected nonzero values until their semantics are supported.
- **Encoding:** identical vocabulary does not mean identical prompts. The official encoder changed how it distinguishes protocol markers from literal input. Test special tokens, reasoning effort, multi-turn history, parallel tool calls and streamed replies against the [1214 reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding), which takes precedence over the Jinja template.

## 3. Expected performance effects

**[INFERENCE]** The estimates apply the 1214 tensor shapes and precisions to the existing 1017 TP2 rank layout. For single-row active projection payloads, count the selected routed experts (6/384 or 3/128), shared and other active matrices. The estimates do not model cache reuse, kernel overhead, KV reads, collective overlap, scratch buffers or actual DRAM transactions.

| Per-rank quantity | 1017 baseline | 1214 estimate | Change |
|---|---:|---:|---:|
| Rank weight data | 98.90 GiB | 99.89 GiB | +0.99 GiB |
| Reported model allocation if other allocations stay fixed | 102.81 GiB | 103.79 GiB | +0.99 GiB |
| Main active projection payload per decoded row | 3,815.09 MiB | 4,110.97 MiB | +7.76% |
| DSpark block projection payload, excluding main input and vocabulary head | 259.59 MiB | 198.38 MiB | −23.58% |
| DSpark main input projection | 56.25 MiB | 37.50 MiB | −33.33% |
| Vocabulary head | 236.72 MiB | 236.72 MiB | Unchanged |

Start qualification with the existing StrixFold settings `MEMORY_LIMIT_GB=110` and `MEMORY_RESERVE_GIB=6`. Do not infer usable headroom from reported model allocation alone. Measure peak GTT, RSS, available system memory, major faults and swap on both ranks under concurrent long prompts.

### Native decode: prioritize Engram

| Main projection group | 1017 MiB/row/rank | 1214 estimated MiB/row/rank |
|---|---:|---:|
| Engram WKV | 84.38 | 300.00 |
| Routed experts | 1,455.47 | 1,468.12 |
| Shared experts | 382.50 | 421.88 |
| Compressor | 10.94 | 35.00 |
| Indexer | 25.25 | 30.50 |
| Other attention | 1,619.84 | 1,618.75 |
| Vocabulary head | 236.72 | 236.72 |

**[INFERENCE]** Engram accounts for about 73% of the additional main projection payload. If all decode time scaled inversely with this payload, 41.05 tok/s would become about 38.1 tok/s. That is a sensitivity calculation, not a forecast. Profile the two FP16 Engram projections first, including their TP2 reduction and opportunities to reuse weights across streams.

### DSpark: measure latency and acceptance separately

**[INFERENCE]** The new 4-bit attention, shared experts and main projection could reduce draft latency. The unchanged vocabulary head becomes a larger share of drafter work. Lower precision may also change acceptance, while the verifier now processes heavier main-model projections. Measure draft time, vocabulary time, accepted tokens per round, accepted tokens per second and verifier time separately. A faster proposal is not an end-to-end gain if more proposals are rejected.

Retain fused vocabulary selection and Markov scoring where correct. Tune K2=8 drafter paths and verification widths 5 through 12 on both coding and prose. Record actual verification rows separately from DSpark's configured block size.

### Prefill: fix K2=5 before timing

The deployed HIP kit has specialized prefill gate/up and down entries for K2 4, 6, 8, 10 and 12, but not 5. The current fast path can select a plan and then return `MissingKernel`. The inventory accepting K2=5 is not sufficient. Implement and verify 2.5-bit unpacking for 64- and 128-row tiles, mixed K2=5 routed and K2=10 shared experts, and split prefill. Confirm that native and verification dispatch avoid a slow generic path on the same eight layers.

DSpark proposes output tokens; it does not accelerate ordinary prompt ingestion. Measure prefill independently from time spent drafting the first output window.

### Concurrency and RDMA

**[INFERENCE]** Unchanged hidden dimensions and TP2 topology suggest similar nominal collective payloads per equivalent window. Different kernel durations can change overlap and exposed wait time. Retain the current scheduler initially. Measure concurrent versus sequential output parity, per-stream fairness, aggregate throughput, rank skew and collective stalls before changing scheduling or transport.

## 4. Quality evidence and limits

The [official 1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md) reports the following results for the upstream models, **not** these local quantizations.

| Upstream benchmark | 1017 | 1214 |
|---|---:|---:|
| Terminal-Bench 4.1 | 39.2 | 61.1 |
| Terminal-Bench Science 0.1 | 11.3 | 46.5 |
| SWE-sweep | 4.9 | 13.1 |
| OSWorld V2.1, offline subset | 74.9 | 83.3 |
| THU-ResearchMath | 42.7 | 65.7 |

DeepSeek reports fewer tool-call round trips through parallel tool calling at comparable total output length. Test that separately with real OMP tasks: successful completion, tool rounds, total tokens and wall time. The [Mia-AiLab quantization report](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/blob/8aa45ea4118eefed38765e226634c1ea4e34279a/README.md) reports 97.13% teacher-forced top-1 agreement with the 1214 source. That is neither DSpark acceptance nor a comparison with 1017.

## 5. Implementation and migration sequence

Source root: `/home/cylon_halo1_ai/loom/deepseek-v4.1-flash/`. The paths below identify the implementation areas reviewed, not changes already made.

| Priority | Work | Primary paths relative to source root |
|---|---|---|
| P0 | Pin the new sources, inventory, encoder and expected tensor counts without weakening 1017 authentication | `host/tools/dsv41-hip/{assets,inventory_checkpoint.py,prepare_inputs.py,verify_inputs.py}` |
| P0 | Build the FP16 rank slices, convert Q/K as required, map Markov tensors and validate APE | `host/zig/src/families/dsv41/{checkpoint,plan,weights}.zig` |
| P0 | Add K2=5 gate/up and down kernels, bind both tile sizes and guard unsupported fast paths | `host/zig/kernels/hip/dsv41/exl3_pf.hip`, `kernels/prefill.hip`, `host/zig/src/families/dsv41/{hip_load,exl3_experts}.zig` |
| P1 | Optimize dense Engram, mixed K2=5/10 decode, K2=8 DSpark and verification | `host/zig/kernels/hip/dsv41/exl3.hip`, `host/zig/src/families/dsv41/{exl3_linear,exl3_experts,prompt,round}.zig` |
| P2 | Retune C2 scheduling and RDMA overlap after numerical qualification | Paired launcher, scheduler and per-rank traces |

### A. Stage without interrupting 1017

1. Finish both Strix2 transfers. Authenticate all core shards, metadata and the two external tables against the pinned revisions. Record local hashes and free disk space on both machines.
2. Keep the existing 1017 bundle, binary, HIP kit, service configuration and hashes unchanged. Prepare a separate 1214 profile. Lock the new launcher and kit to the correct manifests rather than bypassing the existing checks.
3. Validate conversion on representative dense, half-bit, DSpark and Markov tensors before building both full rank caches. Run the official prompt-encoding fixtures, including literal special-token input and tool calls.

### B. Build and verify both ranks

1. Generate a fresh token map, Engram metadata, encoder assets and 1,048,576-row RoPE tables. Do not rely on the preparation script's smaller default. Build both TP2 rank caches under the new bundle name.
2. Verify each cache byte-for-byte against its source slices using `tf-dsv41-check --bytes 1`. Record bundle and kit hashes. Schedule the CPU and disk-intensive work so it does not starve the live service.
3. Transfer the rank-1 artifacts and matching Engram tables to Strix1. The current verification workflow also authenticates the source checkpoint on each host. Account for that disk requirement before copying. Run `verify_inputs.sh` for each rank with the matching bundle hash and full pool size; require a passing report on each host.

### C. Qualify, switch or roll back

1. Drain requests and stop both 1017 ranks together. Do not load both large checkpoints concurrently. If StrixFold supports the exact 1214 pack, benchmark it first, unload it, then load Loom 1214 under matching settings.
2. Start Loom with drafting off. Check 1214 native outputs against an independent compatible reference. Check concurrent versus sequential behavior, tool calls and memory stability. Do not expect token parity between different checkpoint revisions.
3. Enable DSpark and compare against native **on identical 1214 weights**. Check greedy and reproducible seeded cases, rejected proposals, state rollback, long contexts and two-stream interleaving. Investigate any divergence before accepting speed results.
4. Promote only after the checks below pass. Confirm the checkpoint identity, two slots, DSpark state and an actual streamed completion in BeebroxAIDash. If parity, stability or native performance fails, drain 1214, restore the pinned 1017 configuration, binary, kit and caches on both ranks, restart and verify the dashboard endpoint.

## 6. Benchmark and release criteria

The [existing DS41 TP2 comparison procedure](../loom/DS41-EXL3-StrixFold-vs-Loom-TP2.md) describes the local benchmark. The following **measured Loom 1017** rates provide a regression reference, not a matched 1214 competitor. C1 is a single session; C2 is aggregate throughput across two concurrent sessions.

| Workload | Native tok/s | DSpark tok/s | Draft latency ms | Verification latency ms |
|---|---:|---:|---:|---:|
| Coding C1 | 41.05 | 97.20 | 4.99 | 49.56 |
| Prose C1 | 40.46 | 52.12 | 4.92 | 38.42 |
| Coding C2 | 65.70 | 131.91 | 5.66 | 59.48 |
| Prose C2 | 60.33 | 77.55 | 5.74 | 46.51 |

Local 1017 results: `/home/cylon_halo1_ai/loom/deepseek-v4.1-flash/build/ds41-vocab-1797282428/comparison.json`.

| Test | Required measurements |
|---|---|
| Native and DSpark | Coding and prose, C1 and C2, same input token IDs, sampling, output budgets, context occupancy, memory policy and rank placement |
| Prefill and long context | Uncached 2K, 8K, 32K, 64K, 128K, 256K and near-512K prompts; leave room for output and protocol overhead. Record populated lengths, prefill tok/s, TTFT and subsequent decode speed. Fill both slots for C2. |
| Drafter and verifier | Actual widths 5–12, draft and vocabulary latency, verifier latency, proposals, acceptance by position, accepted tokens/s and end-to-end output tok/s |
| Concurrency | Per-stream rates, aggregate overlap-window throughput, p95 inter-token latency, fairness and mixed prefill/decode interference |
| RDMA | Per-rank transmitted/received bytes, payload per verified window and per committed token, collective duration, exposed waits, rank skew and errors. Compare effective payload rate with an independently measured same-size transport baseline. |
| Memory and reliability | Peak GTT and RSS, minimum available memory, major faults, sustained swap activity, failed requests and recovery after cancellation |

Warm each runtime before timing, disable prompt reuse for uncached comparisons, repeat matched workloads and retain raw samples, medians and variation. Separate single-stream from aggregate throughput and report any unsupported combinations explicitly.

**Release decision:** preserve native performance and correct output before optimizing speculation. Investigate any reproducible native slowdown; treat a repeated regression beyond 3% as a stop condition rather than trading it for a faster drafter. Reject persistent paging, unstable serving or unexplained same-weight output divergence. The competitive target is **20–30% higher throughput than StrixFold on the same 1214 pack**. Report each workload separately. If StrixFold cannot run this exact pack, mark the comparison unavailable rather than substituting its 1017 result.
