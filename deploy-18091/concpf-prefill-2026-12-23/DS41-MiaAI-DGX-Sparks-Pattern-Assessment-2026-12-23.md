# MiaAI-Lab DeepSeek-V4.1-Flash-1214 2× DGX Sparks — Pattern Compatibility & Integration Assessment

**Date:** 2026-12-23
**Source repo:** `https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (cloned to strix1 `/tmp/MiaDS41`, HEAD of default branch at inspection time)
**Target engine:** DS41 Loom TP2 on 2× AMD Strix Halo (`strix4` rank 0 + `strix3` rank 1, `gfx1151` Radeon 8060S, 128 GB unified LPDDR5X per node, 100 GbE RoCE between nodes).

---

## 1. What the repo is (and why its headline speed does not transfer directly)

MiaAI-Lab's repo is a **TensorFold CUDA fork** (`tensorfold-dsv41 serve` + `tf-dsv41 follow`), not a Loom IR package. It ships a **Zig host patch series** (`zig/patches/` 68 port patches, `zig/patches-upstream/` 135 upstream patches) that modify TensorFold Zig host sources (`lane_host.zig`, `lanes.zig`, `engram_io.zig`, `model.zig`, `prompt.zig`, `engram_aio.zig`, `weights.zig`), plus **CUDA C++/PTX kernels and Triton AOT cubins** embedded inside those patch diffs.

Crucially, **our Loom DS41 engine shares the exact same TensorFold Zig host lineage** — our `host/zig/src/families/dsv41/` has the same `lanes.zig`, `engram_io.zig`, `prompt.zig`, `model.zig`, `exl3_pf.hip` (`w-pf`'s kernels) structure. Therefore:

- **Host scheduling / Linux I/O / admission patches transfer conceptually and often near-line-for-line** (after adapting to our `coll`/`comm` and RDMA transport APIs).
- **CUDA kernels (`mma.sync`, QMMA FP8 PTX, `prefetch.global.L2`, CUDA-graph stream forks) do NOT run on `gfx1151` HIP.**

Their published 64K cold prefill (`2,906.7 tok/s`, 22.79 s TTFT for 65,552 tokens) and C=1 decode (`66.2 tok/s`) on 2× GB10 rely on **native Blackwell FP8 Tensor Cores (`sm_121` `QMMA.16832`, `mma.sync.m16n8k32` FP8 E4M3)**:
- `PF_DENSE_FP8=1` is **default ON** (`start.sh` / README table): dense prefill EXL3 `mul1` trellis weights are decoded on the fly to **FP8 E4M3** and multiplied on FP8 tensor cores.
- MoE FP8 (`PF_MOE_FP8`) and FP8 Engram `wkv` (`ENGRAM_WKV_FP8=1`) follow the same FP8 tensor-core approach (opt-in).

### Verified hardware fact on Strix Halo (`gfx1151`)
Probed with ROCm 10.0 `llvm-mc -mcpu=gfx1151` and `hipDeviceProp_t`:
- `v_wmma_f32_16x16x32_fp8_fp8`, `v_wmma_f32_16x16x32_fp8_bf8`, `v_wmma_f32_16x16x32_bf8_fp8` are **all invalid instructions on `gfx1151`**. Strix Halo's RDNA3.5 matrix unit is **FP16/BF16 WMMA (`16×16×16`)**, not FP8.
- `hipDeviceProp` on Strix Halo: `multiProcessorCount = 20` WGPs (HIP counts WGPs), **64 KiB LDS per WGP** (64 KiB max LDS per block), **196,608 registers per WGP** (so 256-thread blocks can use up to 256 VGPRs at 3 blocks/WGP).
- LPDDR5X bandwidth roof: measured `combine` kernel sustains **~228 GB/s** against a ~256 GB/s theoretical peak.

**Conclusion:** we cannot adopt their FP8 tensor-core kernels or copy their 2,900 t/s expectation. We must either extract their host-side scheduling/I-O patterns or translate the *algorithmic* ideas (trellis decode out of the inner loop, smaller intermediate precision, overlap) to FP16 WMMA — and measure on `gfx1151`.

---

## 2. Algorithmic ideas tested on Strix 1's `gfx1151` GPU (results — all negative or neutral)

We tested the MiaAI "decode EXL3 outside the GEMM / use simpler matrix dtype" ideas on Strix 1's local `gfx1151` GPU (zero risk to production) before spending any pair window on them:

### 2.1 Pre-decoded `W_q` (fp16) + kit `tri._gemm` vs stock fused `exl3.gemm`
- Setup: stock `exl3.gemm` (`k2=10`, 5 bpw) decodes trellis inside the GEMM. Pre-decoding `W_q` fp16 via `tf_ds_exl3_unpack_k10` once and running the kit's Triton `tri._gemm` (`BM=128, BK=32, GROUP=8, num_warps=8`, exact production variant from kit manifest) isolates GEMM time from decode time.
- Also computed total per-layer prefill attention `W_q` fp16 footprint: ~68M params/layer × 40 layers ≈ **2.7B params → ~5.4 GB fp16 per rank** — small enough to cache in RAM/GPU memory.

| Linear (K × N, `M=1024`) | Stock `exl3.gemm` (`bm=256`) | `tri._gemm` on pre-decoded `W_q` (zero unpack cost) | `unpack + tri._gemm` |
|---|---:|---:|---:|
| `wq_a` (5120×1280) | **0.381 ms (35.3 TF/s)** | 0.530 ms (25.3 TF/s, +39% slower) | 0.557 ms (+46% slower) |
| `wkv` (5120×512) | **0.217 ms (24.7 TF/s)** | 0.253 ms (21.2 TF/s, +17% slower) | 0.266 ms (+23% slower) |
| `wq_b` (1280×16384) | **1.318 ms (32.6 TF/s)** | 2.470 ms (17.4 TF/s, +88% slower) | 2.954 ms (+124% slower) |
| `wo_a1` (4096×1024) | **0.296 ms (29.0 TF/s)** | 0.431 ms (19.9 TF/s, +46% slower) | 0.451 ms (+52% slower) |
| `wo_b` (4096×5120, f32 out) | **1.184 ms (36.3 TF/s)** | 1.720 ms (25.0 TF/s, +45% slower) | 2.053 ms (+73% slower) |

Numerics matched (`cos = 1.000000`, relative L1 error `0.0000`) — the launches were exact. `tri._gemm` is just slower on `gfx1151` than `w-pf`'s hand-tuned HIP `exl3.gemm` (`pf_gemm`). At `M=512`, only `wkv` beat stock (`0.147 ms` vs `0.211 ms`).

### 2.2 `exl3.gemm` occupancy / `BK` / LDS variants (custom WMMA loop, `BM`/`BK`/`APAD`/`minBlocks`)
- All tested variants were **bit-exact (`diff=0`)** against stock `exl3.gemm` (because `exl3.gemm` accumulates WMMA fragments in strict ascending 16-k-tile order, independent of `BK` stage size).
- Increasing block residency to 2–3 blocks/WGP (by shrinking LDS from 59 KB to 18–22 KB and lowering `BM` to 128 or 64, or `BK` to 1) **made it slower** (`wq_a` dropped from **36.8 TF/s → 24.9 TF/s** at 3 blocks/WGP; `wo_b` dropped from **37.0 → 26.5 TF/s**).
- Reducing `BK` from 2→1 at `BM=256` also slowed it (`36.8 → 21.9 TF/s`). Conclusion: `exl3.gemm` is bound by **trellis decode instruction count + LDS staging per decoded weight**, not occupancy or barriers. Stock `BM=256, BK=2` already has the best work-per-decode ratio.

### 2.3 MoE `gu` (`pfmoe::gu_body<K2, 64>` — the exact body used by `native_pf_gate4`/`native_pf_gate6` and `gu64_k6`)
Setup: `H=5120, I=1152, E=384`, `slots=6` routed, random 6 distinct experts per token, `nm=64` jobs, exact `tf_ds_exl3_pf_args` ABI, all variants bit-exact on output `xd` (`diff=0`).

| Variant | `K2=6`, `r=2048` `gu` ms | Mixed `K2=6/8`, `r=2048` `gu` ms | `r=1024` mixed `gu` ms |
|---|---:|---:|---:|
| Stock `kloop3` (`PF_RAWREG=1`, `slc dlc` loads, 4-slot `RawReg` ring) | **11.145** | **11.798** | **9.809** |
| 8-slot `RawReg` ring (`kt+9` prefetch — deeper weight pipeline, +32 VGPRs) | 11.551 | 12.293 | 9.875 |
| Plain cached global loads instead of `nontemporal` (`slc dlc`) | 11.214 | 11.834 | 9.853 |
| Ring-8 + cached loads | 11.656 | 12.223 | 9.889 |
| `PF_GA_GU=1` (global A, no A LDS barriers) + `PF_GAD=3` | 13.503 | 14.332 | 10.373 |

Also noted: `ga_gad3` (`PF_GA_GU=1`) uses almost no activation LDS (fits 3+ blocks/WGP) and is still slower — confirming again that `gu` is **decode-ALU/issue bound**, not occupancy or HBM-latency bound. `down` averaged ~6.2 ms and `combine` ~1.28 ms per chunk.

**Bottom line for prefill kernels:** on `gfx1151` without FP8 WMMA, both `exl3.gemm` and `gu`/`down` in our kit are already at strong local optima for EXL3 trellis prefill. We will not spend further pair windows tweaking their block sizes, prefetch rings, or cache policy flags.

---

## 3. Host & scheduler patterns that DO map cleanly to our engine

| MiaAI pattern (patch) | What it does | Mapping to our Loom DS41 engine | Status with us |
|---|---|---|---|
| **Demand Engram vs speculative prompt batch isolation** (`0048` — split early anchor+2-draft warm from speculative tail batches so demand never head-of-line-blocks on a large batch; slow-read logging) | Prevents small high-priority Engram reads from queuing behind big prompt gathers on a shared queue / shared io_uring | **Maps cleanly — high value.** In our engine `round.zig:1358` decode `engramLand` calls `eh.pool.gather` on the **same single-job `m.epool` `Pool`** used by prompt `engramRows` (`prompt.zig:1659`) and background `ahead` (`prompt.zig:1605`). A decode round needing only `R × 12` (~12–192) row lookups can block behind an in-flight **24,576-row** prompt QLC batch (`Pool.job` single slot, `active==0` barrier). Giving decode its own small `Pool` (8 `regular` workers, 0 prompt-only workers, `pread` on shared read-only `fd_w`/`fd_s`, no `fadvise`/`RowSet`, separate `Pool` struct) removes lock/job-slot queuing while preserving exact output bytes and leaving page cache untouched. | **Implemented (flag `TF_DS_ENGRAM_DECODE_POOL=1`, default off), unit-tested (`test-dsv41-hip-host` RC=0), staged as `bin-concpf2` — loopback A/B next.** |
| **Keep full joint chunk geometry during concurrent prefill** (compare `0077` adaptive `decode_rows` vs our measured `mixed_rows` fragmentation) | Caps prefill piece rows to 512 during decode to protect ITL (in their CUDA Triton kit). In our engine `lanes.zig` `mixed_rows=1024` ALSO splits into `512+512` halves because `PREFILL_SPLIT=256` | In our HIP kernels `exl3.gemm` and `gu`/`down` are **row-invariant in bit-exact k-order**, but 512-row halves average only **~8–9 routed rows/expert/job** (`RB=1` 16-row WMMA tiles mostly padded) vs **32 rows/expert** at 2,048-row joint `fillSplit` — ~45% higher MoE cost per token. Our `TF_DS_FILL_FULL_MIXED=1` keeps 2,048-row joint chunks while decoders run; `TF_DS_FILL_NODRAIN=1` replaces per-chunk `m.stream.synchronize()` with a non-blocking HIP event ring (`elapsedMs` between GPU events) so timed slice budgets are still obeyed in GPU time without draining queued chunks after each chunk. | **Tested in 4-arm loopback 2×2 factorial (`concpfwin-20261223T155957Z`) — results in §4 below.** |
| **Prefill interleave between chunks with Engram `joinAhead`** (`0005` `Stream.between` hook; longest decode freeze 90 s → 1.3 s on their pair, prefill cost +9%) | Runs other streams' decode rounds between prompt chunks after joining Engram read-ahead | We already have this mechanism (`lane_host.sliceNs` `FILL_SLICE_MS=1000` → `fill_pause` → `m.joinAhead()` + `m.stream.synchronize()` → decode rounds). `0005`'s win over their baseline was replacing a *non-interleaved* baseline; ours already interleaves. The residual cost in our concurrent prefill is the per-slice `joinAhead`+sync and the 512+512 fragmentation — which our `P2`/`P3` arms directly address. | Mechanism already present; tuning `TF_FILL_SHARE` / `FILL_SLICE_MS` is config-only and can be swept without code changes. |
| **Engram failure ends pair cleanly instead of hanging peer** (`0035` `EngramRankFault`/`endsPair`, `BadEngramTable` table length check at startup) | A prompt Engram read failure (`ReadFailed`, `EOF`, `RowOutOfRange`, OOM) aborts the pair (exit status 75) rather than leaving the peer waiting forever in an Engram layer collective | Pure Zig host logic. Complements our earlier finding of an upstream `statusFn` segfault (`lane_host.zig:304`) and `FrameTooLong` startup link failures — explicit pair-fault aborts fail fast instead of stranding ranks holding `/var/tmp/halo-gpu.lock`. | **Recommended for adoption** as reliability hardening (not a throughput change). |
| **Engram `io_uring` `reapReady` + 512-entry SQ + bounded `flushSq` 30 s deadline** (`0048`, `0113`) | Reaps available CQEs (`reapReady`) instead of waiting for full fixed batches; 512-entry SQ; bounded non-blocking SQ flush with 50→500 µs backoff | Applies to Linux `io_uring` path in `engram_io.zig` / `engram_aio.zig`. Note we already tested `engram_aio` for prompts and prompt `QD` ring — both rejected by speed in report §9.1. Bounded `flushSq` and `reapReady` for **decode warm** path remain clean reliability/latency candidates. | Selective (host I/O only; avoid prompt O_DIRECT/io_uring paths already measured slower). |
| **Prompt-row `window_rows` / `gemm_rows` thresholds** (`0051` `prompt_rows.zig`) | Routes chunks `< window_rows` (default 64, allow 128) to fused decode-window MoE path and dense linears above `gemm_rows` to prefill GEMM | Only affects short prompts / tail chunks: measured ~40 ms off TTFT for 64–127-token prompts (`WINDOW_ROWS=128`). Zero effect on 64K prefill speed (exact 32×2048 chunks, no tail). | Optional small TTFT QoL for short prompts, low priority vs 64K goal. |
| **Admission oldest-share (`PREFILL_OLDEST_PCT`) & load-time 8-thread `pread` prefetch** (`0099`, `0066`) | Prevents long prompts starving behind repeated short ones; warms rank-cache entries during startup load | Both pure host logic. Load prefetch gave −1.6 s cold load (34.9 vs 36.5 s). Admission fairness is policy-only. | Low risk, optional. |
| **BF16 intermediate `z` for routed MoE `down` → `combine`** (`0130` `PF_MOE_BF16_Y` + `combine_add_bf16`) | `down` writes BF16 `z` instead of FP32, `combine` reads BF16 `z` | Halves `down`/`combine` intermediate traffic (~126 MB write + ~126 MB read saved per layer-chunk → est. ~0.7–1.0 s per 64K), **but rounds intermediate activations** → changes numerics and **breaks L1 exact token-hash parity** on the profile where enabled. | Only usable as a separate non-L1 profile with quality gate, not a drop-in L1 promotion. |
| **Buffered `POSIX_FADV_RANDOM` on Engram fds** (motivated by MiaAI's explicit random-I/O hints / no readahead waste) | Disables kernel 128 KiB readahead around random 4 KiB Engram lookups while keeping buffered `pread` page-cache hits (unlike rejected O_DIRECT) | Pure Linux `posix_fadvise` at `Tables.open` on Engram `fd`s, flag `TF_DS_ENGRAM_FADV_RANDOM=1`, bit-exact bytes. Directly targets measured ~8 KB average I/O size and scale-page eviction. | **Implemented in `bin-concpf2`, unit-tested, staged — window 2 A/B (`FADV_R` arm).** |

---

## 4. Patterns that do NOT map to `gfx1151` / our TP2 engine

| Pattern | Why not |
|---|---|
| **FP8 QMMA prefill (`PF_DENSE_FP8`, `PF_MOE_FP8`)** (`0129`, `0126`/`0026`) | Hard dependency on `sm_89`/`sm_121` FP8 Tensor Core `mma.sync.m16n8k32...e4m3`. Verified `gfx1151` has **no FP8 WMMA** instructions; `__builtin_amdgcn_wmma` supports FP16/BF16 on this GPU. |
| **FP8 `engram.wkv` (`ENGRAM_WKV_FP8=1`)** (`0132`) | Uses FP8 QMMA for prefill and quantizes `wkv` weights to FP8 + per-row scale (changes Engram numerics → breaks L1 parity). Decode-side streaming GEMV gain on GB10 is memory-bound FP8 weight shrinking; our Engram decode `wkv` is a tiny slice of round time. Same file's **bit-exact `fuse_dec` (claimed 7.6× over Triton `_fuse_dec`)** and `rot_in` fusion are CUDA kernels — worth checking what `_fuse_dec` costs in our decode `zip` round telemetry before considering a HIP rewrite. |
| **Attention split-K `Split<2>` 80.5 KiB SMEM (`0020`)** | CUDA SMEM budget (100+ KiB/SM on GB10) vs `gfx1151` 64 KiB LDS/WGP hard limit; CUDA WMMA/PTX layout differs. Our `sparse_attn` LDS/occupancy variant (P5) was bit-exact and only 1–4% faster. |
| **Table-driven L2 prefetch kernels (`l2pf`) on side stream (`0022`, `0039`, `0110`) + `prefetch.global.L2`** | Uses CUDA `prefetch.global.L2` and CUDA-graph stream forks (`0135` fixes `CUDA_ERROR_STREAM_CAPTURE_ISOLATION` on their CUDA graphs). HIP equivalent (`buffer_load` cache hints or dummy-load warm kernel) would need custom HIP work; our prefill compute floor is ALU/trellis-decode bound, not L2-miss bound (`gu` and `exl3.gemm` variants didn't benefit from prefetch rings). |
| **Indexer TP2 row-block split + int64 `allGather` (`0001` C7 indexer split)** | Measured on their pair: ≤0.9% at ≤32K, **+4.25% only at 256K and +7.46% at 400K** (`idx_split_min_comp=65536` compressed keys threshold). At 64K tokens we are below break-even after paying the extra allGather collective. |
| **RDMA proxy `idle nap` (`0010`), proxy CPU pin (`0068`), `roce_verbs` inline RC writes (`0111` `TF_TP_ROCE_INLINE`)** | `0010` reduces proxy CPU from ~100% → ~11% idle — our prefill process CPU usage is already only **~1.4–2.1 cores total**, and TP collective wire wait (`x_attn + x_moe`) is only **~1.4 s of the 34.5 s compute floor**. `0111` modifies `roce_verbs.zig` (verbs RC inline writes); our transport is Loom's `loom_rdma` / `link.zig` — different transport implementation. |
| **KV spill / KV-shard tiers (`0013`, `0014`, `0015`, `0018`, `0019`, `0021`, `0022`) and memory reclaim (`STREAM_LAZY`, `memguard`)** | Capacity / context-pool features (1M context on 2× GB10 with 8–11 GiB free RAM). Not prefill throughput features; our production context/pool sizing and GTT limits already run cleanly. |

---

## 5. Additional host experiments tested on loopback (none promoted)

Three more flag-gated host/I-O candidates were implemented in branch `agent/ds41-18091-concpf` (default off, `test-dsv41-hip-host` unit tests RC=0 for every build) and A/B tested on loopback with stock production restored and verified on exact hashes (`8449496b…` / `e9c53358…`) after each window:

- **`TF_DS_ENGRAM_DECODE_POOL=1` (`DPOOL`, adapted from MiaAI `0048` demand-vs-prompt batch isolation):** decode `engramLand` (`round.zig`) uses a dedicated 8-worker `Pool` instead of the shared single-job-slot `m.epool`. Goal: keep a ~12-row decode Engram lookup from waiting behind a 24,576-row prompt QLC batch.
- **`TF_DS_FILL_FULL_MIXED=1` (`P2`) + `TF_DS_ENGRAM_DECODE_POOL=1` (`FULL_DPOOL`):** full 2,048-row joint `fillSplit` chunks while decoders run (avoiding the 512+512 split of `mixed_rows=1024`) paired with the decode pool (without non-draining `NODRAIN`).
- **`TF_DS_ENGRAM_FADV_RANDOM=1` (`FADV_R`):** `posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM)` on Engram file descriptors at `Tables.open` — disables kernel 128 KiB readahead on scattered random Engram `pread` (we measured ~8 KB average I/O size on 4 KiB lookups) while keeping buffered `pread` and warm page-cache hits (unlike rejected `P1` O_DIRECT). Bit-exact row bytes.

### 5.1 Window 2 (`concpf2win-20261223T162004Z`) — concurrency & initial solo results

All four arms passed **L1 33/33 token-hash parity**. Concurrency measured with `conc_one.py` (two 900-token decode streams live during one cold 64K prompt; `cached_tokens=0` on all runs). Note only one `conc_one` sample per arm, so concurrency tail numbers have high variance.

| Arm | Solo cold 64K runs (`prefill_s`, t/s) | Solo median t/s | Conc. 64K prefill t/s (s) | Decode ITL during p50 / p95 / p99 ms (max of 2 streams) |
|---|---|---:|---:|---|
| `M2_base` (stock M2) | 36.09 (1816), 49.24 (1331), 47.39 (1383), 47.84 (1370), 42.88 (1528) | **1,383** | **1,395.3** (46.97 s) | 63.5 / **1,184.7** / 1,304.4 |
| `FADV_R` (`FADV_RANDOM`) | 36.70 (1786), 37.77 (1735), 35.27 (1858), 36.59 (1791), 41.95 (1562), 40.49 (1618) | 1,760 | 1,090.2 (60.12 s) | 1,139.7 / **3,134.8** / 3,604.0 |
| `DPOOL` (`DECODE_POOL`) | 47.28 (1386), 36.24 (1808) | 1,597 | 1,174.9 (55.78 s) | 64.7 / **2,897.7** / 3,269.5 |
| `FULL_DPOOL` (`FULL_MIXED` + `DPOOL`) | 48.52 (1351), 48.45 (1353) | 1,352 | 1,371.2 (47.80 s) | 64.0 / **1,234.4** / 1,441.6 |

Phase attribution from `zip_clocks` summary records:
- Non-Engram GPU phase sum (`nonEG`) is **33.1–35.7 s on every run of every arm** — GPU compute floor unchanged.
- On slow solo runs the mechanism is clear and asymmetric: **rank 1 `eg_rows` jumps from ~1.2 s to 12.4–14.6 s**, and rank 0 (`eg_rows` 0.5 s every run) blocks in `x_engram` (11.8–13.9 s) at the Engram collective waiting for rank 1. Rank 1 is the only rank configured with `TF_DS_WEIGHT_CACHE=buffered` (`RowSet` + private reflink `prompt_fd` + per-chunk `fadvise(DONTNEED)`).
- Decode ITL during prefill has p50 ~63 ms on M2; p95 ~1.15–1.2 s reflects the `FILL_SLICE_MS=1000` slice rhythm between decode rounds, not `Pool` lock serialization (`DPOOL` did not improve ITL p95 and increased it to ~2.9 s in this sample).

### 5.2 `FADV_RANDOM` counterbalanced `ABBA` crossover (`fadvabba-20261223T164925Z`) — rejected

Window 2's solo median of 1,760 vs 1,383 t/s for `FADV_R` used different prompt indices (`6–11` vs `1–5`) in different time periods, and QLC stall frequency fluctuates over tens of minutes. A counterbalanced `ABBA` crossover was run on identical prompts with a fresh server process per arm (`cached_tokens=0` on all 16 timed runs):

| Pair cell | Prompts | Stock M2 `prefill_s` (median t/s) | `FADV_RANDOM` `prefill_s` (median t/s) |
|---|---|---|---|
| Cell A (`M2_A` then `FADV_A`) | 6, 7, 8, 9 | **35.22, 35.40, 35.40, 35.69 s** → **1,851.7 t/s** (4/4 < 36 s) | 38.87, 41.10, 47.22, 36.07 s → **1,640.4 t/s** |
| Cell B (`FADV_B` then `M2_B`) | 10, 11, 12, 13 | **36.24, 36.04, 36.33, 36.42 s** → **1,806.6 t/s** (4/4 < 36.5 s) | 49.92, 36.55, 47.47, 48.31 s → **1,368.8 t/s** |

`FADV_A` L1 parity: **33/33 PASS** (as expected — `FADV_RANDOM` is bit-exact). On identical prompts with counterbalanced order, stock M2 produced 4/4 clean runs in both cells while `FADV_RANDOM` produced medians **4.6 s and 11.6 s slower**. Window 2's apparent `FADV_R` gain was QLC time luck; kernel `readahead` was actually helping Engram locality. **`FADV_RANDOM` rejected.**

### 5.3 Net conclusions from these host-pattern passes

- None of `FULL_MIXED` (`P2`), `NODRAIN` (`P3`), `DPOOL`, `FULL_DPOOL`, or `FADV_RANDOM` beats stock M2. **Production M2 stays on promoted M2**; all new flags default off and are never set on production.
- Host-level tweaks did not lower the **~34 s non-Engram GPU compute floor**, and they did not stop the stochastic **rank-1 `eg_rows` 12–14.6 s QLC bursts** (`RowSet`/reflink/fadvise on rank 1 is a prime suspect, tested separately in a config-only stock-binary crossover).
- Reaching 2,400 tok/s at 64K (27.31 s) on `gfx1151` without FP8 WMMA requires either a breakthrough in trellis-decode/WMMA kernel throughput well beyond our `exl3.gemm`/`gu` variants tested here (e.g., a fundamentally different weight representation or bit-packing for prefill), or eliminating the multi-second rank-1 Engram `pread` tail bursts so runs reliably sit in their ~35.2–36.3 s (~1,810–1,860 t/s) clean band — still ~15–16 s short of 27.3 s on GPU compute alone. **The 2,400 t/s target is a hard GPU-compute problem on this hardware at current precision**, not solvable by host I/O flags alone.

---

## 6. Config-only rank-1 `TF_DS_WEIGHT_CACHE=off` `ABBA` crossover (`r1wcabba-20261223T171100Z`) — rejected

Following the observation that rank 1 `eg_rows` bursts to 12–14.6 s on slow runs while rank 0 stays at ~0.5 s, and rank 1 alone sets `TF_DS_WEIGHT_CACHE=buffered` (`RowSet` + reflink `prompt_fd` + per-chunk `DONTNEED`), we ran a counterbalanced `ABBA` crossover **on unmodified stock M2 binaries** changing only that line on rank 1 (`WEIGHT_CACHE=off`). Five cold 64K runs per arm (`cached_tokens=0` on all 20 timed runs); L1 parity 33/33 PASS on both arms that ran it.

| Cell | Prompts | Stock M2 `prefill_s` (median) | Rank-1 `WEIGHT_CACHE=off` `prefill_s` (median) | Rank-1 `eg_rows` range |
|---|---|---|---|---|
| Cell A (`M2_A` then `R1OFF_A`) | 6–10 | 35.32, 35.36, 47.42, 40.44, 47.25 s (**40.44 s**) | 37.92, 36.68, 36.97, 38.26, 42.81 s (**37.92 s**) | M2 0.78–13.28 s vs OFF **0.64–0.94 s** (Cell A clean) |
| Cell B (`R1OFF_B` then `M2_B`) | 11–15 | 47.04, 36.15, 36.85, 57.94, 47.19 s (**47.04 s**) | 38.06, 48.63, 62.29, 42.14, 50.46 s (**48.63 s**) | OFF **12.1–25.5 s** bursts still occur; M2 also 11.4–12.6 s |

- **Pooled 10 runs per side:** `M2` median 43.74 s, mean 43.10 s, max 57.94 s, 4/10 <40 s; `R1OFF` median 40.20 s, **mean 43.42 s**, **max 62.29 s**, 5/10 <40 s. Median improvement does not replicate across cells (Cell A −2.5 s, Cell B **+1.6 s worse**) and pooled mean is slightly worse.
- Rank-1 `eg_rows` 12–25 s QLC bursts happen **even without `RowSet`/fadvise**, proving `RowSet` is not their root cause.
- Concurrency on the paired first cell: `M2_A` conc prefill **1,404.7 t/s**, ITL during p95 ~1,179–1,184 ms vs `R1OFF_A` **1,330.9 t/s**, ITL p95 ~1,281 ms (slightly worse). **Rejected.**

![Paired ABBA crossovers](figures-2026-12-23/fig_pf_host_pass_results.png)

**Final promotion status for this pass:** production remains on stock promoted M2 (`8449496b…` / `e9c53358…`, verified healthy). Every candidate from this pass — MiaAI FP8 QMMA (hardware-unsupported on gfx1151), pre-decoded `W_q`+`tri._gemm`, `exl3.gemm` occupancy/BK variants, MoE `gu` ring/cache/global-A variants, `P2` `FULL_MIXED`, `P3` `NODRAIN`, `DPOOL`, `FULL_DPOOL`, `FADV_RANDOM`, and rank-1 `WEIGHT_CACHE=off` — was tested honestly and either lost on strix1 microbench or failed to beat M2 reproducibly on loopback. All code changes live on branch `agent/ds41-18091-concpf` behind default-off flags only.
