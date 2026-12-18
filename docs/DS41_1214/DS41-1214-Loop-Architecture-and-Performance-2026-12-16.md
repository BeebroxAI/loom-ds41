# DeepSeek V4.1 Flash 1214 EXL3 — Loom loop-adapter fork

**Engineering report · 16 December 2026 UTC · Strix4 + Strix3 · comparison service `:18091`**  
[Measurement appendix: JSON, token IDs, timers, job IDs and source hashes](DS41-1214-Loop-Architecture-and-Performance-2026-12-16.json)

## Decision

**Keep L1 as the default.** The fork can serve stock, single-pass adaptation and real recurrence from the same resident model. The implementation establishes a way to test whether extra computation buys better answers. It has not yet demonstrated that it does.

- **L2 is the low-cost challenger.** It lost 3.3% versus L1 with DSpark on the measured prose prompt. One pair is not enough to distinguish that small gap from normal variability.
- **L4 is a depth experiment, not a throughput upgrade.** DSpark improved L4 by 40.9% relative to its own native path. Against L1 with the same acceleration, L4 was still 14.1% slower. All three profiles solved the same three screening tasks.
- **The largest service risks are 64K prefill variability and two-stream throughput.** Neither should be attributed to recurrent execution: the dashboard measured stock L1. The target of 20–30% over StrixFold is unproven; there is no matched StrixFold run in this dataset.

This report assembles existing development measurements. No fresh workload was run. A single observed rate is not a sustained performance guarantee, and these are not model-card results.

## 1. What is running

| Component | State and implications |
|---|---|
| Reference | Adapter-free Loom 1214 on `:18089`, offloaded. Saved tags `1214-no-adapters-20261216` (package) and `1214-no-adapters-engine-20261216` (engine). Reference and fork measurements are sequential, not simultaneous. |
| Fork | `comparison/1214-18091`; `dsv41-1214-loom-ab.service`. The branch name identifies the fork, not a claim that the latest deployment has been pushed. The appendix fingerprints the reviewed files. |
| Hardware | Two AMD Strix Halo nodes, gfx1151. Strix4 is rank 0 and API head; Strix3 is rank 1. Two-way tensor parallelism over RDMA/RoCE, HIP graphs and a ROCm 10 runtime. This is the project's Zig/HIP deployment, not a generic `loom-serve` benchmark. |
| Model | [Mia-AiLab 1214 EXL3 v3, 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw). Shared rank-local base weights, Engram tables and draft model. Text and image inputs configured; the tests below are text only. |
| Capacity | Live health reported `ok`, not warming, three model IDs, batch limit 4 and 524,270 usable context tokens. The configured 1,048,576-token pool is shared. Two full 512K allocations consume it; four full 512K contexts are **not** supported concurrently. Capacity is not evidence of a completed 512K run. |
| Access | [API model list](http://192.168.88.240:18091/v1/models) · [Load models](http://192.168.88.235:5555/models) · OMP on Strix1 and Bosgame1. Select the ID per request. No weight reload or additional port is required. |

### Profiles and layer schedule

Layer numbers are zero-based and inclusive. A visit means executing one target layer in a forward round, not generating a token. The same schedule applies during prompt processing and target verification.

| Profile / request `model` | Execution | Target visits |
|---|---|---:|
| L1 Stock · `dsv41-1214-loom-ab` | Layers 0–39 once; no adapter. Internal control for fork overhead. | 40 |
| L2 Efficient · `dsv41-1214-loom-ab-efficient` | Layers 0–39 once. TinyERC1 rank-32 LoRA on 30–35 and 36–37. No recurrent re-entry. | 40 |
| L4 Recurrent · `dsv41-1214-loom-ab-max` | Layers 0–23 → adapted 24–35 → learned re-entry → adapted 24–35 again → adapted 36–37 → 38–39. Rank-16 LoRA and rank-128 entry. | 52 |

**L4 does not mean four passes.** It reuses 12 physical layers for one additional pass, adding 30% more target visits without loading a second base checkpoint. Its checkpoint contains parameters for a third pass. The deployed implementation uses `entry.p1` and validates but does not execute `entry.p2`. L3 is not exposed: no qualified intermediate 1214 checkpoint was available. L2 is a single-pass control, not an L3 substitute.

### How the fork isolates requests

1. **Dispatch.** The API resolves the exact model ID to a profile. The head transmits it in both prefill and verification frames. Missing adapters and unsupported profiles fail rather than silently reverting to stock. The loader checks the 1214 bundle fingerprint, HIP/TP2 plan, tensor dimensions and SHA-256 digests on both ranks.
2. **Adapter math.** L2 changes query, KV, attention output and shared-expert down projections. L4 additionally adapts grouped attention output and the shared-expert gate/up projections. Each TP rank uses the corresponding input or output slice of the low-rank factors. Row-parallel contributions use the existing reduction. Neither profile rewrites the EXL3 base weights.
3. **Re-entry.** Before layer 24, L4 saves the hidden state and lagged hyper-connection state. After layer 35, a learned gate blends the saved anchor with the normalized first-pass output and a low-rank correction across four 5,120-wide streams. It restores the anchor's lagged state and runs the same adapted core again. Layers 36–37 are adapted but run only once.
4. **Attention and cache safety.** Compressed KV sources precede the repeated core. The repeated visit has its own rolling attention buffers per layer and slot; it does not duplicate the whole long-context pool. Adapter requests bypass stock prompt-only snapshots. Each profile has separate graph captures. DSpark taps follow the loop, so the drafter sees the final pass.
5. **Concurrency.** Same-profile windows take the direct batched path. Mixed windows are grouped by profile, verified separately and written back to their original output slices. This preserves identity, but a mixed batch cannot be priced like one homogeneous batch. Four active requests do not imply four simultaneous target passes.

**Checkpoint provenance:** [TinyERC1, step 66](https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter/tree/84e121c178a6e9f4eb021f259cec765e4ee3d0ac/checkpoints/tiny-erc1) · [Mixture88 1214, step 128](https://huggingface.co/mixture88/DeepSeek-V4.1-Flash-1214-Loop/tree/5e234edc344766c26495f7d7dce4173c83219d79). Source under `kit-1214/`: `adapters.sh`, `pair.sh`, `serve-1214.conf`, `dsv41-1214-loom-ab.service`, `kernels/decode.hip`, and `host/zig/src/families/dsv41/{lora,workspace,depth,model,lanes}.zig`.

## 2. Correctness and operational achievements

- **Stock control:** the saved `:18089` and final `:18091` L1 trials match task and token hashes for a one-token probe and both native and drafted 49-token JSON answers. This checks the tested path, not universal equivalence.
- **Draft verification:** all six native/DSpark pairs across the three profiles and two short prompts had identical generated token IDs within profile. The L4 2,151-token prefill pair also matched. Each mixed-stream result matched its solo profile's output. Cross-profile prose differs, as expected from changing the target. Greedy equality is not a sampled-distribution test or proof of quality.
- **Implementation checks recorded during deployment:** 160 Zig tests (75 engine, 14 API, 71 lane host), six economics tests, and HIP/NumPy checks at 1, 5 and 17 rows. No independent full-model reference comparison against the adapter authors’ engines is claimed.
- **Operator workflow:** the dashboard now exposes profile selection for Decode, Prefill, Quality and Tool Eval, and distinguishes serving from dashboard-verified warm-up. Saved results retain the requested ID. Live dropdowns, port reset, disabled offline selection and Tool Eval command preview were checked. Dashboard checks: 97 server and 93 frontend tests, TypeScript and production build. Tool Eval execution still needs its runner on Strix4.

## 3. What the adapters cost

### Matched single-stream prose

One request per cell at 19:40 UTC. Same 33-token prompt about a language for migratory birds, 146 generated tokens, no cached prompt tokens, greedy sampling, seed 471, thinking off. All six responses reached the length cap. The server reports decode throughput for 145 post-first-token positions; TTFT is time to first token. The graph counters show replay, no fresh captures and no eager rounds. End-to-end time is server-reported, not client/network time.

| Profile | Native tok/s | DSpark tok/s | DSpark vs own native | DSpark vs L1 DSpark | DSpark TTFT ms | DSpark total s |
|:---|---:|---:|---:|---:|---:|---:|
| L1 | 38.90 | 45.55 | +17.1% | reference | 183.7 | 3.367 |
| L2 | 37.80 | 44.03 | +16.5% | -3.3% | 187.1 | 3.480 |
| L4 | 27.76 | 39.11 | +40.9% | -14.1% | 241.9 | 3.949 |

### Why DSpark helps L4 most

| Profile | Native target ms/round | DSpark target ms/round | Draft ms/round | DSpark rounds | Accepted / proposed | Committed / round |
|:---|---:|---:|---:|---:|---:|---:|
| L1 | 25.70 | 35.74 | 4.59 | 79 | 66/144 (45.8%) | 1.84 |
| L2 | 26.45 | 37.93 | 6.61 | 74 | 71/152 (46.7%) | 1.96 |
| L4 | 36.02 | 50.78 | 4.60 | 67 | 78/147 (53.1%) | 2.16 |

All native requests took 145 post-first-token rounds. Target time is the sum of `rounds_by_rows` milliseconds divided by round count, weighted by the actual width mix. Draft time is the `draft_ms` sum divided by rounds. These are server timers, not isolated GPU kernel times, and are not assumed to be exactly additive. The observed rounds span one to six target rows, not a fixed draft depth.

L4 takes **36.02 ms per native round versus 25.70 ms** for stock. Repeating the core costs more than its 30% increase in visits alone would suggest. DSpark reduces L4 to 67 target rounds and commits 2.16 tokens per round. It saves many expensive rounds but does not erase the cost of each one. L2's draft timer was higher on this pair; repeat before attributing it to adapter work. The profiles generate different continuations, so proposal acceptance is not a controlled measure of drafter quality across targets.

**A short structured answer gives a different ranking.** On the JSON squares task, native/DSpark rates were L1 39.74/96.95, L2 39.14/104.39 and L4 29.00/67.78 tok/s. All returned the correct 16 integers. L4 omitted spaces and used 34 rather than 49 tokens. These are short, predictable completions with some graph capture; do not use the 104.39 figure as sustained prose speed.

### Concurrent mixed profiles

Four simultaneous requests, same 33-token prose prompt, each capped at 146 output tokens. Rates are per request, not the throughput of a common steady-state interval.

| Request | Decode tok/s | TTFT ms | Server total s | Token sequence vs solo |
|:---|---:|---:|---:|---:|
| L4 DSpark | 14.06 | 452 | 10.766 | exact match |
| L1 DSpark | 13.50 | 649 | 11.387 | exact match |
| L2 DSpark | 13.15 | 211 | 11.240 | exact match |
| L4 native | 11.22 | 885 | 13.804 | exact match |

The mixed run demonstrates isolation under load, not efficient homogeneous batching. Graphs were captured during this run. Different completion windows make summing the four rates misleading. There is no matched all-L2 or all-L4 C4 result here.

### Does the extra work buy better answers?

A one-attempt DSpark screen scored three short tasks (`dedupe`, `ledger`, `alias`). Each profile generated 32 tokens in total. Energy is integrated AMD GPU hwmon from both nodes, not wall power. The runs are short enough that sampling and background power matter.

| Profile | First-try passes | Elapsed s | Median TTFT ms | GPU J/success |
|:---|---:|---:|---:|---:|
| L1 | 3/3 | 1.112 | 245.2 | 84.2 |
| L2 | 3/3 | 1.112 | 249.3 | 92.1 |
| L4 | 3/3 | 1.430 | 320.2 | 122.1 |

No additional successes were observed. L4 used about 45% more measured GPU energy per success than L1 in this screen. The cost *per additional success* is undefined, not zero. The panel was too easy to establish a quality advantage; the prose was truncated and not graded. The dashboard had no saved 18091 Quality run at the reporting cutoff.

## 4. Stock fork versus the previous service

These are historical BeebroxAIDash jobs on the same pair of hosts. **All `:18091` rows here are L1.** They do not measure L2 or L4. Jobs used the service defaults; the dashboard records do not expose per-request draft counters. Do not mix their rates with the instrumented single-stream exercise above.

### Decode — 200 output tokens per request, prose

| Clients | 18089 aggregate tok/s | 18091 aggregate tok/s | Change | 18091 mean stream tok/s | 18091 mean TTFT ms |
|:---|---:|---:|---:|---:|---:|
| 1 | 62.51 | 60.06 | -3.9% | 60.06 | 165 |
| 2 | 83.35 | 73.59 | -11.7% | 39.54 | 306 |
| 3 | 98.45 | 97.95 | -0.5% | 34.71 | 399 |
| 4 | 104.12 | 102.38 | -1.7% | 27.29 | 498 |
| 5 | 92.91 | 92.47 | -0.5% | 33.89 | 1903 |
| 6 | 100.12 | 97.07 | -3.0% | 32.52 | 2905 |

All 21 requests in each sweep completed with the requested token count and no failed streams. Aggregate throughput is the dashboard wave metric, not the sum of mean per-stream rates. C4 was the highest measured aggregate. At C5–C6, client demand exceeds the active-slot limit; TTFT rises sharply without a throughput benefit. C2 is the largest relative stock deficit. The preceding 18089 run also reached 81.88 tok/s at C2, so the 73.59 result deserves a controlled repeat. This was not an interleaved A/B test.

### Prefill — TTFT-derived input tok/s

| Target | 18089 18:16 | 18089 18:20 | 18091 19:43 | Change vs 18:20 | 18091 TTFT s |
|:---|---:|---:|---:|---:|---:|
| 64K | 1,288.75 | 1,999.36 | 1,225.62 | -38.7% | 53.76 |
| 128K | 1,834.58 | 1,922.77 | 1,712.57 | -10.9% | 76.82 |

Two successful samples per size per job, zero reported cached prompt tokens, lower-middle rate selected. Actual fork prompts were 65,556 and 131,091 tokens. Earlier reference runs differ sharply: the 64K gap is **−38.7%** against 18:20 but **−4.9%** against 18:16. At 128K those gaps are −10.9% and −6.7%. The service therefore has a reproducibility problem as well as a lower latest result. Zero prompt-cache hits do not establish cold Engram rows, filesystem pages or SSD caches.

The only longer direct L4 probe in this comparison used 2,151 prompt tokens with repeated filler. It took 1.477 s native and 1.474 s drafted for prefill (1,456 and 1,459 input tok/s using server prefill time). This is not a 64K/128K comparison. DSpark primarily changes generation; it does not skip target prompt processing.

**Storage context.** The inherited recipe uses Engram scale read-ahead, a buffered worker weight path and a plain worker table layout. Earlier paired storage traces localized 281.464 of 302.716 ms of excess Strix4 latency to the NVMe setup-to-completion interval across 191 matched synchronous 4 KiB reads. That 92.98% is a fraction of *excess read latency*, not inference time. The trace did not isolate NAND, encryption, power states or throttling as the cause of these later runs. See the project archive `DS41_1214/nvme-optimisation/README.md`.

## 5. What to do next

1. **Protect the control.** Repeat 18089 versus 18091 L1 in alternating order on the same idle pair. Prioritize C2 and 64K/128K. Fix prompt seeds, output lengths and draft settings; separate cold and warm runs. Record both ranks’ Engram wait, physical read latency, graph capture and RDMA wait alongside TTFT. Do not infer a regression from one fast reference.
2. **Measure quality before optimizing recurrence further.** Use the same held-out coding, tool-use and long-context tasks for all profiles with a fixed retry budget and blind scoring. Track first-pass success, total time and joules per solved task. Repeat native/drafted parity at the production sampling settings. Promote L4 only if better outcomes pay for its extra time.
3. **Separate scheduler cost from depth cost.** Benchmark warmed homogeneous C1–C4 per profile before mixed C2–C4; record actual overlapping-token throughput, p95 TTFT, verification widths and idle gaps between profile groups. For L4, profile repeated attention, shared-expert LoRA and the workspace entry separately.
4. **Qualify the long-context claim.** Run matched L2/L4 64K and 128K, then populated 512K admission and stability. A capacity setting alone is not a throughput or correctness result. A new matched StrixFold comparison is required before claiming the 20–30% target.

## Reproduction and evidence index

In [Decode](http://192.168.88.235:5555/bench/decode), [Prefill](http://192.168.88.235:5555/bench/prefill) or [Quality](http://192.168.88.235:5555/bench/quality), select **Strix4 → 18091 → Configuration → Model**. For OMP on either client, use `omp --model ds41-1214-loom-ab/<model-ID>` with an exact ID from section 1. Direct requests go to `http://192.168.88.240:18091/v1/chat/completions`; use `draft: false` for native and `draft: true` for DSpark. Check `speculative.proposer.profile` and `target_layers_per_round` rather than inferring the path from the port.

The companion JSON contains the synthetic prompts, direct responses including token IDs, stock-control hashes, power samples, per-run timers and dashboard rows without stream payloads. The port query can include host-wide history; these rows were identified by both `config.port` and `config.modelId`. All times below are UTC on 16 December 2026.

| Job | Port | Started UTC | Dashboard job ID |
|:---|---:|---:|---:|
| Decode | 18091 | 19:48:07 | `001afca1-4540-4d9a-b510-49afe2aa8bff` |
| Decode | 18089 | 18:12:54 | `90066d1d-f34b-4fad-bbbf-bdf603b1b81e` |
| Decode | 18089 | 17:33:01 | `7c1d55b6-d098-4b11-8c6c-e68704ee3f51` |
| Prefill | 18091 | 19:43:52 | `517722f7-857b-49db-89b3-bd8c70faa765` |
| Prefill | 18089 | 18:20:10 | `5e68f487-b8a3-4b06-ac73-5de252a1b7ba` |
| Prefill | 18089 | 18:16:08 | `9bb70258-a35e-480c-9af7-cf38a2f69f9a` |

