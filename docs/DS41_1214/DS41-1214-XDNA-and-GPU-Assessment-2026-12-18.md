# DeepSeek 4.1 Flash 1214: where XDNA can help

**BeebroxAI · Engineering assessment · 18 December 2026 · BBX-DS41-XDNA-001**

Strix4 (head) and Strix3 (worker) run the 1214 EXL3 v3 2.9 bpw model with two-way tensor parallelism (TP2). This report distinguishes measurements on that pair, published results on other systems, and proposals not yet tested. The original L1/L2 release was restored on port 18091. The experimental scorer and lookahead are not production defaults.

## 01   Decision and performance budget

**Keep the target and its verifier on the GPUs.** First close the GPU kernel gap for three and four streams. In parallel, test whether an NPU can prepare the next request’s draft while the GPU verifies a different request. For single-stream work, start with large prompt projections rather than moving the whole drafter.

![Measured costs per round: native versus DSpark, with expert execution and routing combined.](DS41-1214-XDNA-figures/01-round-cost.png)

The 46.18 ms speculative round verified 3.66 rows on average. A verification row is not an emitted token. Timers overlap; the bars are not a stacked total. The instrumented run is not production throughput.

| Throughput goal | Native saving per round | DSpark saving per round |
| --- | ---: | ---: |
| +5% | 1.33 ms | 2.20 ms |
| +10% | 2.54 ms | 4.20 ms |
| +20% | 4.66 ms | 7.70 ms |
| +30% | 6.46 ms | 10.66 ms |

At fixed accepted tokens per round, the required saving is round time × gain / (1 + gain). Even removing all 5.14 ms of draft time would give at most 12.5% if it were entirely exposed. The 20–30% objective requires faster verification, more accepted tokens, or both.

## 02   What the pair actually delivered

The control and treatment used the same candidate binaries. The treatment enabled Strix3 Engram lookahead and Strix4 NPU scoring together. This comparison does not isolate either change. C denotes simultaneous streams; rates are aggregate generated tokens per second, excluding the first token.

| Streams | Native control | Native trial | DSpark control | DSpark trial |
| --- | ---: | ---: | ---: | ---: |
| C1 | 40.44 | 40.46 | 66.49 | 66.57 |
| C2 | 59.36 | 59.30 | 81.54 | 80.95 |
| C3 | 58.60 | 59.02 | 67.55 | 67.85 |
| C4 | 64.40 | 64.15 | 69.30 | 70.28 |

C1–C2 used coding and prose; C3–C4 mixed tasks. Four timed greedy batches per cell are a screening sample. The rates pool equal-work decode time. They do not prove a repeatable gain. The 5% C4 target is 72.76 tok/s, not yet met.

**NPU scope.** One column calibrated confidence for the row allocator after the GPU drafted. It did not compute transformer layers. Of 459 submitted chain scores, 439 were used and 20 timed out. The target GPU still verified every accepted token. Two-device scalar comparison covered 133,120 score values. Median socket round trip was 92.6 µs on Strix3 and 91.0 µs on Strix4; p99 was 333.0 and 319.3 µs. These are small-kernel results, not matrix benchmarks.

**Checks.** All 3,264 output IDs across 90 matched requests agreed, including sampled cases. Four matched long-input answers agreed without KV reuse. All ten C1/C4 fallback requests matched after shutting down the scorer. These checks do not certify new adapter arithmetic or full-context quality.

**Prefill.** Median 8K first-read throughput rose from 1,752 to 1,769 tok/s; changed-header warm throughput from 1,775 to 1,804. The 16K case moved from 1,810 to 1,813. Different first-read inputs and OS residency prevent causal attribution. Later-chunk worker wait fell from 261 ms to 5 µs total, but initial reads remained exposed. Both engine processes recorded zero storage writes in these windows.

## 03   Previous NPU integrations: what transfers

**Closest local evidence.** The 1214 scorer is the only measured XDNA computation in this fork’s comparison. Both machines passed four hardware reference trials each. There is no matched measurement here for full DSpark, LoRA or recurrent blocks running on XDNA. The public StrixFold 1017 results and 1214 patch reviewed do not supply a comparable NPU on/off result [1–2].

**Same checkpoint family, different engine.** DeepStrix uses a five-layer INT8 predictor to fetch cold experts early, normally looking two layers ahead. Its experimental prefill path is optional. Its single-machine official-weight deployment reports 556.9 tok/s at 16K and 537.3 at 64K. Those are whole-engine rates, not an isolated NPU speedup. Our packed TP2 experts are resident; Engram table reads are a different problem. Do not copy its SSD prefetch policy without measuring misses and read amplification [3].

**Closest published DSpark experiment.** Ember used DeepSeek V4 Flash, not our 1214 EXL3 build. It kept the authoritative target on GPU, placed resident draft projections and shared experts on XDNA, and routed draft experts on the CPU. Different generations and different workloads gave opposite results [4].

| Ember workload | Target only | Hybrid | Change |
| --- | ---: | ---: | ---: |
| Gen52, two sessions, fixed task | 21.236 | 31.518 | +48.4% |
| Gen53, serial, 100 prompts | 20.031 | 14.876 | −25.7% |

The first result is aggregate tok/s with every proposal block accepted. The second is wall tok/s after a verifier correction; all 100 outputs matched. Neither comparison was against production GPU DSpark. The reported gain cannot be assigned to the NPU alone.

**Decision.** Test cross-request overlap against GPU DSpark, including difficult prose and tool requests. Keep a GPU-only path for C1, low acceptance and stalled devices. Do not move routed experts to CPU by default.

## 04   Why prefill deserves a separate trial

Other engines demonstrate a crossover with prompt size, not a universal NPU multiplier. These are external measurements on Strix Halo, not forecasts for DeepSeek. TTFT means client time to first token.

| Published test | GPU only | Hybrid | Outcome |
| --- | ---: | ---: | ---: |
| hipfire Flash-Next, 16K TTFT [5] | 7,878 ms | 7,085 ms | −10.1% |
| gufo Qwen3.6 MoE, 8K [6] | 2,862 tok/s | 3,134 tok/s | +9.5% |
| gufo GLM-5.3 Flash, 2K [6] | 634 tok/s | 626 tok/s | −1.3% |
| gufo GLM-5.3 Flash, 8K [6] | 630 tok/s | 740 tok/s | +17.5% |

hipfire overlapped two projection banks; decode remained GPU-only. Gufo’s numerical checks differ by model and do not establish token identity for 1214. REM measured GPU decode losses of 4.8% with a small-row NPU load and 16.4% with a large-row load at full duty. Its BFP8 matrix test used a minimum 128-row tile, not a 5-row draft [7].

![Two independent prompt tiles share the machine; the next projection must finish before the GPU consumes it.](DS41-1214-XDNA-figures/02-prefill.png)

Use two fixed buffers per rank. Start with independent rows of one dense projection whose input already exists. Never assume a later transformer layer is ready. Test 128, 256, 512 and 2,048 rows. Include packing, fences and GPU slowdown. Disable overlap when a foreground decode misses its latency budget.

## 05   GPU first: the 12-row boundary

The target selects six of 384 routed experts plus one shared expert. Its 40 layers use hidden width 5,120 and intermediate width 2,304, split to 1,152 locally. Existing HIP code groups rows by expert and fuses gate/up work. Repeating those changes would not address the remaining gap.

![Draft transformer rows by participating stream count; three and four streams exceed the current specialized path.](DS41-1214-XDNA-figures/03-widths.png)

The draft pass builds five transformer rows per participating stream even when the scheduler requests fewer Markov steps. The specialized draft expert path requires at most 12 rows and compatible weight geometry. The observed mean pass times attributed to participating requests were 4.58, 5.42, 6.90 and 9.06 ms at C1–C4. Shared passes appear in multiple request records. Measure actual pass counts before attributing the slowdown to dispatch.

**Experiment 1.** Record selected kernel, row count, unique experts, membership histogram and shared-expert occupancy. Add 16- and 20-row capacity variants behind a switch. Publish four or eight rows at a time; keep sparse experts on small tiles. Test widths 5–12, 13, 15, 16 and 20; leave the single-row path intact.

**Experiment 2.** Count split-K scratch, counters, activation rereads, spills and local-memory use. Fuse only where reduction order is preserved. Compare a separate shared-expert tile against the existing combined kernel. Reject extra dispatches that cost more than the bytes saved.

**Bandwidth check.** The earlier per-rank model estimates 4.65 GB per native token, including 1.55 GB routed, 0.44 GB shared and 0.16 GB router reads. At 210.6 GB/s the latter three imply 10.2 ms versus 10.37 ms profiled. This is a byte model, not a DRAM counter. Measure actual reuse before claiming saturation.

## 06   XDNA drafting: overlap before replacement

The drafter consumes target taps 37–39, maintains a 128-position window and runs three transformer stages. Each uses three of 128 routed experts plus a shared expert. The TP2 vocabulary head covers 129,280 tokens. The rank-256 Markov loop chooses tokens in sequence; confidence then informs verification depth.

![Proposed two-session execution. The GPU alone authorizes output; an overdue draft is discarded.](DS41-1214-XDNA-figures/04-overlap.png)

**First remove redundant work.** If the scheduler asks for fewer than five positions, test projecting only consumed head rows. Keep the full transformer block where attention requires it. Preserve per-stream strides, sample keys and winner selection. Compare to the full projection on both ranks.

**Start with bounded work.** Compare fused GPU confidence against combining the 5,376-input confidence head with NPU calibration. Start the first Markov bias row while the GPU computes logits; retain the 256-row hot cache. Later choices depend on earlier winners. Do not submit five independent predictions. Absorption alone cost 0.27 ms; try partial tap projection only if it overlaps and matches the original order.

**Then test one resident branch.** Run the shared draft expert or dense projections on each local NPU while the GPU handles routed work. Keep the existing ordered TP merge. Compare with the fused GPU path. For a vocabulary split, test 10%, 25% and 50% NPU shares. A BF16 rank-local head is about 631 MiB versus 237 MiB packed; avoid expanding all weights by default.

Shortlisting, a compact independent drafter and a complete XDNA transformer are later research options. Never prune the target. For sampling, verify the proposal law and target correction, not just greedy agreement.

## 07   LoRA: exploit the independent branch

L1 has no adapter. L2 TinyERC1 uses rank 32 at layers 30–37. L4 Mixture88 uses rank 16 at layers 24–37, including a second visit to 24–35. No qualified L3 intermediate checkpoint was available. L4 is not four passes [8–9].

![Parallel base and low-rank projections share one input. An ordered merge precedes the existing consumer.](DS41-1214-XDNA-figures/05-lora.png)

| Per TP rank | L2 | L4 |
| --- | ---: | ---: |
| Adapted layer visits | 8 | 26 |
| Projection types | 5 | 8 |
| Adapter sites per pass | 40 | 208 |
| FP32 factors, excluding entry and scratch | 44.1 MiB | 66.8 MiB |

At an illustrative 90 µs per serialized handoff, one request per site would cost 3.6 ms for L2 or 18.7 ms for L4 before arithmetic. This is a warning based on a small socket test, not an adapter timing. The earlier L2 native penalty was only 0.75 ms per round. Avoid one socket call per projection.

**Controls in order.** Fuse the GPU addition first. Compare NPU down-only against a complete low-rank branch. Group query-down with KV and L4 shared gate with up where inputs match. Respect input/output sharding for query-up, attention output and shared-down, and the rank-local groups for L4 output-A. Merge at the original arithmetic boundary, before TP where required.

Keep BF16 inputs, FP32 factors, reduction order and output rounding. A late adapter is mandatory work: recompute it on GPU from the retained input. Never skip the delta or silently change precision.

## 08   L4: prepare the anchor early

L4 executes 52 target visits instead of 40. It runs layers 0–23, adapted layers 24–35, one learned re-entry, the same adapted core again, then layers 36–39 with adapters on 36–37. The implementation uses entry.p1, not entry.p2. Repeated attention uses separate state.

![Recurrent schedule with an optional anchor preparation branch. The second core pass depends on re-entry.](DS41-1214-XDNA-figures/06-loop.png)

The entry uses four hyper-connection streams. Its main FP32 factors map 10,240 to 128 to 5,120 and occupy about 7.5 MiB. Test preparing the anchor normalization while the GPU completes the first core visit. Only test splitting the down projection if FP32 reduction order can be reproduced. Preserve lag, both RMS normalizations, epsilon, gating and the exact BF16 conversion point.

| Historical matched prose | Native step | Native tok/s | DSpark tok/s |
| --- | ---: | ---: | ---: |
| L1 stock | 25.70 ms | 38.90 | 45.55 |
| L2 TinyERC1 | 26.45 ms | 37.80 | 44.03 |
| L4 recurrent | 36.02 ms | 27.76 | 39.11 |

These earlier profile comparisons are not the C1–C4 replay. L4’s 10.32 ms extra native time includes 12 additional transformer visits, not just adapter math. Measure entry-only time before porting it. Offloading the entry does not eliminate the second pass. Skipping recurrence changes the model and requires a separately named quality experiment.

## 09   Execution order and release gates

**A. Establish the controls.** Use production GPU DSpark as the primary control, alongside native with drafting bypassed and a separate draft-unloaded run. Separate lookahead and scoring with four arms: neither, lookahead only, scorer only, both. Keep service, weights, prompt hashes, adapter, sampler, clock policy and cache conditions fixed.

**B. Work in parallel, measure serially.** Implement GPU width selection and unused-head-row removal independently. On each NPU, benchmark 1, 2, 4 and 8 columns where supported. Sweep real draft and prefill shapes, FP32 accumulation capability, mapping, coherence, pinned memory, transfer time, package power and GPU throughput under concurrent load. Do not assume zero-copy interoperability.

**C. Integrate one dependency at a time.** Use fixed buffers, device fences, generation and stream IDs, cancellation and bounded outstanding work. Keep the socket path as the failure-isolation control. Start with prompt tiles and a resident draft branch across independent sessions. Measure ready-before-use rate, fallback count, acceptance, verified tokens per round and GPU idle time. Never publish speculative KV or stale slot data.

**D. Test adapters separately.** Profile fused GPU L2, then L4 entry, then grouped L4 LoRA. Compare each to its own unmodified profile, including recurrence, vision and mixed-profile scheduling. Keep the original route immediately selectable on both ranks.

**Promotion rule.** Bracket each candidate with controls and collect at least six timed samples per cell. Require at least 5% repeatable improvement on the intended workload, no credible native, prefill or tail-latency regression, and no correctness failures. Test C1–C4, short and long coding, prose, tool use, an agent task, 8K/32K prefill and retrieval near half and full configured context. Check concurrent pool capacity, cancellation and NPU failure. Report negative results.

**Operational limits.** Watch both NVMe and NIC sensors, swap, GPU residency and SSD read amplification. After one reload Strix3 reported 66.85 °C composite and 95.85 °C on Sensor 1; nine seconds later 55.85 and 62.85 °C with no composite alarm. Both NICs read 97 °C. These readings alone do not prove throttling. Avoid back-to-back reloads without cooldown.

## 10   Evidence and provenance

**System controls.** On the tagged RoCE v2 path, SL3 moved about 82.35% of received Loom-window bytes to hardware priority 3. Warm instrumented prefill changed from 1,222 to 1,223 tok/s, and collective host time from 194.51 to 194.79 µs per round. Six 64-token replies matched. CPU keep-awake yielded 1,783 tok/s between 1,791 and 1,793 controls; fabric clocks remained near 1.6 GHz. Neither change warrants deployment.

**Local evidence.** Dates are UTC. The 18 December replay uses the original checkpoint plus isolated test binaries. N1/D1 are graph-clock profiles; SL tests use graph-disabled timing. Production service rates, host waits, device clocks and synthetic dispatch tests answer different questions.

- [18 December comparison and physical counters](qos-ndraft-20261218T043732Z/comparison.json)
- [Native N1 profile](passthrough-20261218T040221Z/N1.log) and [drafted D1 profile](passthrough-20261218T040221Z/D1.log)
- [16 December weight and compute model](critical-20261216T020748Z/timings.json)
- [Adapter schedule and historical results](DS41-1214-Loop-Architecture-and-Performance-2026-12-16.md)
- [GitLab checkpoint](https://gitlab.beebrox.com/beebrox_ai/loom-ds41) · kit 65bcbd05be41 · engine 998029ce6108

**Primary sources.** Published measurements are attributed to their authors, not reproduced on our pair. The Markdown edition includes direct links.

1. [StrixFold 1017 · TP2 results](https://github.com/Shoestring-dev/StrixFold/blob/main/tools/dsv41-hip/RESULTS.md)
2. [StrixFold 1214 · experimental EXL3 patch](https://github.com/AmesianX/strixfold-1214)
3. [DeepStrix v0.0.1 · benchmarks and XDNA router options](https://github.com/HawgAuto/DeepStrix)
4. [Ember · XDNA2 heterogeneous prototype, Gen52 and Gen53](https://github.com/otheru-ai/ember/blob/main/docs/xdna2-moe-prototype.md)
5. [hipfire 0.4.2 · NPU trunk auto versus off](https://hipfire.dev/benchmarks/0.4.2/)
6. [gufo-laguna · Strix Halo prefill and numerical checks](https://github.com/fewtarius/gufo-laguna/blob/fork-enhancements/README.md)
7. [REM · XDNA2 shape and contention measurements](https://github.com/boxwrench/REM/blob/main/docs/strix-halo-npu-measured-map.md)
8. [TinyERC1 · pinned checkpoint](https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter/tree/84e121c178a6e9f4eb021f259cec765e4ee3d0ac/checkpoints/tiny-erc1)
9. [Mixture88 1214 Loop · pinned checkpoint](https://huggingface.co/mixture88/DeepSeek-V4.1-Flash-1214-Loop/tree/5e234edc344766c26495f7d7dce4173c83219d79)
