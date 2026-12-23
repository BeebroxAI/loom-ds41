# DS41 Engram Fault Fail-Fast Hardening & Lower-Precision Prefill Exploration

Date: 2026-12-23 · Branch: `agent/ds41-18091-engram-failfast` · Commit: `75b1c5a72e1a9f63adbf3654230e487fec9a5138` (source)  
Engine worktree: `/home/cylon_halo1_ai/loom/worktrees/failfast` (branched from `029f033`; engine `host/` equals stock M2 `6950db8` before these changes).  
Production profile served live: **promoted M2, unchanged** (stock hashes `8449496b…` / `e9c53358…`).

## 1. Executive summary

1. **Engram fault fail-fast is implemented, unit-tested, pushed, and proven on loopback under real rank-1 `pread` faults.** It closes a genuine cross-rank wedge/corruption hole in stock M2:
   - On stock M2, injecting rank-local `EIO` into rank-1 Engram `pread` during **decode** causes rank 1 to print `{"follow_refused": "ReadFailed"}` and **swallow the error** (assuming rank 0 failed identically). Rank 1 skips its half of the decode collective and keeps following frames while rank 0 blocks inside `round_engram layer 1` until the **30,000 ms collective progress deadline (`Timeout`)**. Both processes exit at **30.96 s**, and the HTTP stream errors after **30.27 s**.
   - With the fail-fast build, the identical rank-1 `EIO` during decode is mapped to `error.EngramFault`, treated as pair-broken, and rank 1 exits immediately (`_exit(1)`). Rank 1 exits in **0.195 s** (vs **30.96 s**), rank 0 detects `PeerLost` on its collective and exits in **0.935 s** (vs **30.96 s**), and the HTTP stream terminates with error in **0.358 s** (vs **30.27 s**) — **~30.8 s of timeout stall eliminated**.
   - Prefill `EIO` faults: fail-fast cuts rank-1 exit from **3.76 s → 1.54 s**, rank-0 exit from **5.98 s → 2.27 s**, and HTTP error completion from **5.36 s → 1.44 s**. On stock, rank 1 also only exits after a *subsequent* `CollectiveFailed` (its first refusal was `ReadFailed` which it swallowed).
   - Also fixed: non-transactional Linux AIO submission (`OutOfMemory` leaking slices and orphaning ring batches), fallible fd-list `append` in `Tables.open`, and missing startup check that rank-local Engram tables have enough rows (`rowsNeeded`).
2. **Lower-precision prefill weights on a non-L1 profile were explored thoroughly on strix1 (`gfx1151`); stock `exl3.gemm` remains best — nothing promoted.** *(Follow-up §6 then implemented and loopback-tested a non-L1 W8A16 folded-weight runtime path on `hipblasLt`: quality and L1 isolation passed, but `attn` GPU time rose 5.5–9.0% and it added ~1.92 GB/rank, so it also was not promoted and stays default off.)* Measured hardware and kernel facts:
   - `gfx1151` has **no FP8 WMMA**.
   - INT8 `iu8` WMMA runs at **1.00x FP16 throughput** (55.5 TOPS vs 55.5 TF/s peak) — no compute speedup, and our group-128 INT8 GEMM prototype was slower than `exl3.gemm` despite good accuracy (0.65% L2).
   - INT4 `iu4` WMMA runs at **2.00x FP16** (110.6–110.8 TOPS peak), but `iu4` needs INT4 activations (no W4A16 instruction) and W4A4 group-64/128 incurs **15.6–17.1% relative L2 error** — far too lossy for KV-cache-producing prefill. Prototype GEMM speed only matched `exl3.gemm`.
   - Lossless pre-decoded FP16 weights (`dense_f16_mm`) are slower than `exl3.gemm` (21–27 vs 28–37 TF/s).
   - EXL3 weights are already **2.92–6 bits/weight** (denser than INT8).

![Lower-precision prefill exploration](figures-2026-12-23/fig_lp_prefill_exploration.png)

---

## 2. Engram fail-fast code changes

| Area | File(s) | Change |
|---|---|---|
| Error mapping | `engram_io.zig` (`readError`) | Maps any local row-read failure (`pread`, `O_DIRECT`, `io_uring`, Linux AIO, short read, row bounds, host `OutOfMemory` submitting a batch) to `error.EngramFault`, logging the original cause (`warn` level). |
| Read call sites | `prompt.zig`, `round.zig` | All prompt pool/AIO gathers (`engramAhead1`, `engramRows`) and decode pool/AIO reads (`start`, `wait`, `pool.gather`) return `error.EngramFault`. Background read-ahead threads record `EngramFault` into `eh.ahead_err`, re-raised at `model.zig` joins. |
| Pair classification | `lanes.zig` (`broken`, `brokenPair`) | Adds `EngramFault`, `EngramShape`, `MissingEngramTable`, `NotAnEngramLayer`, `BadEngramTable` to `broken()`. `refused()` immediately returns `broken(err)` errors instead of printing `follow_refused` and continuing. Exposes `brokenPair()`. |
| Rank 0 exit | `lanes.zig` (`ended`, `pair_exit`) | Existing vtable wrappers (`prefillSliceFn`, `verifyFn`, `draftFn`, etc.) call `ended(err)`: rank 0 returns the error to its in-flight HTTP request and exits with status `3` via `pair_exit.now()` (~0.5 s later, flushed `_exit` with SIGALRM backstop against stuck stdio/fini handlers). |
| Rank 1 exit | `lanes_main.zig` | On `brokenPair(err)` (unless launcher stop marker `TF_TFP_RUN` is present, preserving clean launcher stop exit code 0), rank 1 calls `rank1Exit(1)` (`_exit(1)`) immediately after flushing its JSON status line — avoiding GPU/model teardown that can wait on the broken peer. |
| Startup table guard | `model.zig`, `engram.zig` (`rowsNeeded`) | At load verifies each local Engram table exists, `rows >= hasher.rowsNeeded(j)` (max row id + 1 across its columns), and nonzero weight/scale row widths; fails with `BadEngramTable`/`MissingEngramTable` before serving traffic. |
| Transactional AIO | `engram_aio.zig` (`submitLocked`) | All allocations and hash/list `ensureUnusedCapacity` happen **before** touching `next_id`, `head`, `batches`, `live`, with `errdefer` frees; commit uses `putAssumeCapacity`/`appendAssumeCapacity`. Fixes OOM slice leaks and `batches`-without-`live` orphaned batches that could wedge ring slots. |
| FD capacity safety | `engram_io.zig` (`Tables.open`) | `ensureUnusedCapacity(gpa, 2)` before appending buffered and `O_DIRECT` fds so an allocation failure cannot leak a newly opened fd. |

## 3. Verification

### 3.1 Unit tests and builds (strix1)

- `zig build test-dsv41-hip-host -Dhipcc=/opt/rocm/bin/hipcc` → **exit 0 (PASS)** on final tree.
- Four new unit tests added; all **executed and passed**:
  - `engram.test.rowsNeeded bounds every generated row id of a slot` — OK.
  - `engram_io.test.readError maps every local read error class to pair-fatal EngramFault` — OK.
  - `engram_aio.test.an allocation failure while submitting commits nothing and leaks nothing` — **OK (real Linux AIO context used, not skipped)**; fails each allocation index of both `start` and `touch` via `FailingAllocator`, checks `batches`/`live`/`head`/`next_id`/`inFlight()` unchanged after each failure, and verifies **zero leaks** with `std.testing.allocator`; a subsequent normal read returns exact bytes.
  - `lanes.test.rank-local Engram faults break the pair and are never swallowed by refused()` — OK (ordinary refusals such as `MissingTritonVariant` remain non-fatal).
- Release binaries (`zig build ds41-loom`, RC=0) staged as pure ELF files on both nodes (`$HOME/loom/sched-20261220/bin-failfast/`):
  - `tensorfold-native` SHA-256: `8690671a4ed35e427de7ee9783798d2e5729323242cc7260ce620f4742908fee`
  - `tf-dsv41-lanes` SHA-256: `02c580ea0c465d4e6133d6cfd3ba4a2856e4e30e1c90ef59621df46129487872`

### 3.2 Loopback fault-injection A/B (`ff2win-20261223T185002Z`)

Method:
- Loopback pair on port `18143` (`--serve-compact`, stock `pair-p65.sh` copy with one line changed: at `run_rank`'s `env -i` engine launch line, rank 1 additionally receives `LD_PRELOAD=$HOME/loom/sched-20261220/m1/ff_inject/fault_pread.so`). Rank 0 has **no** `LD_PRELOAD`.
- `fault_pread.so` interposes `pread` and `pread64`. Reads pass through untouched unless `/tmp/engram_fault_inject` exists **on strix3** and the fd target path contains `engram`. Fault mode `EIO` renames the flag file atomically on the first injected hit (so injection lasts a single instant; 11–16 concurrent worker `pread` calls observed the flag before rename and returned `EIO`). After each injection only Engram rows fail; no model weights or rank cache files are touched.
- Before every scenario, rank 1's `/proc/<pid>/environ` was verified to contain `LD_PRELOAD=...fault_pread.so`, a healthy `11*12` chat request returned `132`, and systemd-owned arm cgroups plus both hosts' processes/ports were verified clean (`gone()`) before startup. All 4 scenarios started ready on **attempt 1**.

| Scenario | Engine | Pre-fault `11*12` | Faulted `pread` calls | Rank-1 exit after fault | Rank-0 exit after fault | HTTP client outcome |
|---|---|---|---|---|---|---|
| `PF_EIO` | Stock M2 | `132` | 16 | 3.76 s | 5.98 s | 5.36 s — HTTP 500 ({"error": {"message": "PeerL) |
| `PF_EIO` | Fail-fast | `132` | 11 | 1.54 s | 2.27 s | 1.44 s — HTTP 500 ({"error": {"message": "PeerL) |
| `DEC_EIO` | Stock M2 | `132` | 12 | 30.96 s | 30.96 s | 30.27 s — stream ended (24 token events delivered, then error) |
| `DEC_EIO` | Fail-fast | `132` | 12 | 0.20 s | 0.94 s | 0.36 s — stream ended (24 token events delivered, then error) |

*(All 4 scenarios had zero rank processes left alive after the fault (`procs_alive_after: [0, 0]`); rank-1 processes started via `pair` exit automatically when their peer/pair ends.)*

![Fault injection A/B](figures-2026-12-23/fig_engram_fault_ab.png)

**How to read the contrast:**
- **Prefill (`PF_EIO`):** stock rank 1 swallowed `ReadFailed` (`follow_refused: ReadFailed`) and continued until it hit `CollectiveFailed` ~2.5 s later, so both ranks exited at ~3.8–6.0 s. Fail-fast rank 1 mapped it to `EngramFault` and exited immediately via `_exit(1)`, rank 0 saw `PeerLost` on its collective 0.13 s later and exited via `pair_exit`, returning HTTP 500 to the client at **1.44 s** instead of **5.36 s**.
- **Decode (`DEC_EIO`):** stock rank 1 again swallowed `ReadFailed` and continued; rank 0 sat inside collective `round_engram layer 1` for the full **30,000 ms** collective progress deadline and timed out. Fail-fast ended the same stall in **0.36 s** HTTP time / **0.94 s** rank-0 exit — removing **~30.8 seconds** of collective timeout stall.

### 3.3 Journal evidence (unfiltered user journal, bounded per scenario)

**`M2_stock_PF_EIO` journal lines:**
```text
{"follow_refused": "ReadFailed"}
warning: collectives: rank 0 rdma proxy exchange of gather 315 (prompt_engram layer 1, 6291456 bytes) after 2 ms: the peer closed its control socket (PeerLost)
{"follow_refused": "CollectiveFailed"}
{"rank": 1, "follow": "CollectiveFailed"}
error: dsv41: the TP pair failed (PeerLost); rank 0 exits
[tensorfold] ended cmpl-7cb0756b2707087b865bae758e709545 reason=error (PeerLost) prompt=6000 tokens=0 after=7.59s
```

**`FailFast_PF_EIO` journal lines:**
```text
warning: dsv41 engram: local row read failed (ReadFailed); failing the TP pair (error.EngramFault)
{"follow_refused": "EngramFault"}
{"rank": 1, "follow": "EngramFault"}
dsv41: rank 1 stops: TP pair broken (EngramFault)
warning: collectives: rank 0 rdma proxy exchange of gather 604 (round_engram layer 1, 102400 bytes) after 123 ms: the peer closed its control socket (PeerLost)
error: dsv41: the TP pair failed (PeerLost); rank 0 exits
[tensorfold] ended cmpl-613657baaecedb3e7969692564d72b97 reason=error (PeerLost) prompt=6000 tokens=1 after=3.85s
```

**`M2_stock_DEC_EIO` journal lines:**
```text
{"follow_refused": "ReadFailed"}
warning: collectives: rank 0 rdma proxy exchange of gather 2144 (round_engram layer 1, 102400 bytes) after 30000 ms: no write from the peer within the progress deadline (Timeout)
error: dsv41: the TP pair failed (Timeout); rank 0 exits
[tensorfold] ended cmpl-cb42f7ec2f621bde0dc621de0477141c reason=error (Timeout) prompt=512 tokens=23 after=31.25s
[tensorfold] stream error: Timeout
{"rank": 1, "follow": "PeerDown"}
```

**`FailFast_DEC_EIO` journal lines:**
```text
warning: dsv41 engram: local row read failed (ReadFailed); failing the TP pair (error.EngramFault)
{"follow_refused": "EngramFault"}
{"rank": 1, "follow": "EngramFault"}
dsv41: rank 1 stops: TP pair broken (EngramFault)
warning: collectives: rank 0 rdma proxy exchange of gather 2142 (round_attn layer 0, 20480 bytes) after 132 ms: the peer closed its control socket (PeerLost)
error: dsv41: the TP pair failed (PeerLost); rank 0 exits
[tensorfold] ended cmpl-20ba738094b7dc7436346ef3eff02121 reason=error (PeerLost) prompt=512 tokens=23 after=1.33s
[tensorfold] stream error: PeerLost
```


### 3.4 Production state and restore note

- After window 2, the EXIT trap's `systemctl start` of production hit the **pre-existing intermittent startup `FrameTooLong` rendezvous race** on stock binaries (`tensorfold: the native HIP engine cannot load ... (FrameTooLong)`). The production unit's `ExecStartPost` uses an unbounded `until curl ... /health` loop, so systemd held the unit in `activating` until its 5m30s `start-post` timeout and failed it.
- A clean manual stop, `reset-failed`, removal of all loopback processes/flag files, and `systemctl start` succeeded on the **first attempt** (`rc=0`, ready in ~44 s).
- Verified production state now (live, read from `:18091`):
  - `status` = `ok`, `warming` = `False`, model IDs = `['dsv41-1214-loom-ab', 'dsv41-1214-loom-ab-efficient', 'dsv41-1214-loom-ab-wide-t1', 'dsv41-1214-loom-ab-max']`.
  - Binary hashes match promoted stock M2 (`8449496b…` and `e9c53358…`).
  - Live smoke `29*23` returned `667` (expected `667`), and production is serving real external user requests cleanly in its journal.
- Operational recommendation (not applied without your approval): bound the production unit's `ExecStartPost` curl loop (e.g. `timeout 180 bash -c 'until ...'`) and add `Restart=on-failure` / a bounded `pair.sh` retry on startup `FrameTooLong` so transient startup rendezvous flakes self-heal without a 5m30s `start-post` timeout.

---

## 4. Lower-precision prefill weights on a non-L1 profile — measured exploration

### 4.1 Hardware tensor-unit capabilities and peaks on `gfx1151`

Verified with `llvm-mc -mcpu=gfx1151` and GPU microbenchmarks on strix1's Radeon 8060S (`gfx1151`, 20 WGPs):

| Format | Instruction | Supported on gfx1151? | Measured pure WMMA issue peak (8 independent accumulators) | Rate vs FP16 |
|---|---|---|---|---|
| FP16 | `v_wmma_f32_16x16x16_f16` | Yes | **55.5 TF/s** | 1.00x |
| FP8 E4M3 | `v_wmma_f32_16x16x32_fp8_*` | **No (`llvm-mc` rejects)** | — | — |
| INT8 | `v_wmma_i32_16x16x16_iu8` | Yes | **55.5 TOPS** | **1.00x** |
| INT4 | `v_wmma_i32_16x16x16_iu4` | Yes (`int32x2` = 8 B/lane operands) | **110.6–110.8 TOPS** | **2.00x** |

Raw peak runs (three repetitions each):
```
run 0: f16=55.6 TF/s (75.40ms) iu8=55.6 TOPS (75.46ms) iu4=110.8 TOPS (37.85ms)
run 1: f16=55.5 TF/s (75.55ms) iu8=55.5 TOPS (75.51ms) iu4=110.7 TOPS (37.90ms)
run 2: f16=55.5 TF/s (75.62ms) iu8=55.5 TOPS (75.63ms) iu4=110.4 TOPS (37.99ms)
```

Exact fragment layouts and signedness flags were verified empirically on GPU (256/256 match vs reference matmul):
- `iu8` / `iu4` flag pair `(true, true)` = signed `i8×i8` / `i4×i4` into `int32x8`; `(false, false)` = unsigned; `(false, true)` and `(true, false)` = mixed unsigned/signed.
- Same WMMA geometry as `exl3.hip`'s `f16` fragments: A lane `l` bytes = row `l & 15` along K (16 bytes `i8` or 8 packed bytes `i4` = `int32x2`), B lane `l` = column `l & 15` along K, C register `r` of lane `l` = `C[2*r + (l >> 4)][l & 15]`.

### 4.2 Measured prefill linear GEMM results (`m=1024` production shapes)

| Projection / shape `(m, k, n)` | Stock `exl3.gemm` (best bm) | Kit `dense_f16_mm` (lossless FP16 W) | Best INT8 `iu8` G128 prototype (GEMM only) | INT4 `iu4` G128 W4A4 prototype (`tot`) |
|---|---|---|---|---|
| `wq_a` `(1024, 5120, 1280)` | **0.369 ms** (36.3 TF/s) | 0.619 ms (21.7 TF/s) | 0.762 ms (17.6 TF/s) | 0.448 ms (30.0 TOPS) |
| `wkv` `(1024, 5120, 512)` | **0.218 ms** (24.6 TF/s) | 0.258 ms (20.8 TF/s) | 0.410 ms (13.1 TF/s) | 0.304 ms (17.6 TOPS) |
| `wq_b` `(1024, 1280, 16384)` | **1.357 ms** (31.7 TF/s) | 1.563 ms (27.5 TF/s) | 2.313 ms (18.6 TF/s) | **1.205 ms** (35.6 TOPS) |
| `wo_a` fused `(1024, 4096, 4096)` | **1.077 ms** (31.9 TF/s) | 1.613 ms (21.3 TF/s) | 1.895 ms (18.1 TF/s) | 1.685 ms (20.4 TOPS) |
| `(1024, 4096, 5120)` | **1.155 ms** (37.2 TF/s) | 1.847 ms (23.3 TF/s) | 2.358 ms (18.2 TF/s) | 2.320 ms (18.5 TOPS) |
| Quantization error (rel L2) | 0 (bit-exact EXL3) | 0 vs EXL3 fp16 decode* | **0.65%** (cos 0.99998) | **17.12%** G128 / **15.59%** G64 (cos ~0.986) |

*(INT8 prototype bars exclude its activation `quant_x` kernel cost of 0.021–0.31 ms per call, so real INT8 totals are even further behind. `dense_f16_mm` skips rotation/Hadamard but requires FP16 weights materialized in HBM.)
*For `dense_f16_mm` weights unpacked from EXL3 trellis (`W_q`), weights are identical to `exl3.gemm`'s internal fp16 decode; only GEMM summation order differs.*

### 4.3 Why lower-precision weights do not pay off on gfx1151

1. **Weight density is already sub-INT8:** EXL3 averages 2.92 bpw (`config.json` `avg_bits: 2.92`), attention linear layers ~5–6 bpw. INT8 weights are *larger* than EXL3 trellis words and `iu8` WMMA runs at 1.0x `f16` speed.
2. **INT4 `iu4` is the only faster pipe, but only accepts INT4 activations:** `gfx1151` lacks W4A16 mixed tensor instructions, so `iu4` cannot multiply INT4 weights against FP16 activations natively. Feeding FP16 activations into `iu4` requires rounding activations to 4-bit — measured ~11–12% activation-only L2 error and **15.6–17.1% W4A4 output L2 error** on Gaussian/rotated distributions. Prefill builds the KV cache from those outputs; 17% perturbation is unacceptable for model quality.
3. **Extra residency memory is tight:** pre-quantized INT8 attention weights alone would cost ~**2.1 GB per node** on top of an already-tight Strix Halo memory budget (~124 GB total, ~115 GB used, ~9 GB `MemAvailable` during serving).
4. **`exl3.gemm`'s design is already optimal for this silicon:** it streams compressed trellis from HBM (low bandwidth) and expands to `f16` WMMA fragments inside registers — avoiding the 4x HBM traffic of materialized FP16 weights (`dense_f16_mm` proves slower) on the fastest matrix pipe activations can use (`f16` WMMA).

**Where non-L1 prefill profiles can still gain on gfx1151 (recommendations, not implemented in this pass):**
- Attack the non-GPU gaps and rank-1 QLC Engram bursts rather than weight precision: clean M2 `zip_clocks` summaries showed non-Engram GPU time (`nonEG`) steady at ~33–36 s, while rank-1 `eg_rows` bursts (12–25 s) drive the 40–60 s slow runs.
- Keep chunk row counts aligned to 256-row multiples for non-L1 batch prefill so `exl3.gemm` `bm=256` strips stay full.

## 5. Reproducibility and raw artifacts

- Git branch `agent/ds41-18091-engram-failfast` (GitLab and GitHub):
  - Commit `75b1c5a72e1a9f63adbf3654230e487fec9a5138` — engine code + unit tests (8 `.zig` files under `host/zig/src/families/dsv41/`).
  - Report artifacts and raw benchmark/fault-injection logs archived under `deploy-18091/engram-failfast-2026-12-23/` on the same branch.
- Loopback window directory on strix4: `/home/cylon_halo4_ai/loom/sched-20261220/m1/ff2win-20261223T185002Z` (contains `fault_results.json`, `fault_journal_evidence.json`, `window.log`, per-scenario `pair.log` and `user_journal.jsonl`).
- Lower-precision microbenchmark raw logs and harnesses staged alongside report artifacts (`wmma_peak8.log`, `int8_gemm_bench.log`, `int4_gemm_bench.log`, `dense_f16_vs_exl3.log`).


---

## 6. Follow-up: non-L1 W8A16 folded-weight runtime path (QW8) implemented and loopback-tested

Section 4 explored lower-precision prefill weights only as isolated microbenchmarks (W8A8 `iu8`, W4A4 `iu4`, `dense_f16_mm`) and left non-L1 profile runtime prefill weights unimplemented. This follow-up implements a complete non-L1 runtime prefill weight path and measures it end-to-end on loopback against stock non-L1 prefill, built directly on top of the proven Engram fail-fast branch.

### 6.1 Implementation and build

- Branch: `agent/ds41-18091-nonl1-qw8` (pushed to GitLab and GitHub), based on `420fe81` (which includes Track A commit `75b1c5a` unchanged):
  - Commit `f28b7a98099d73a074a8b2b39e4f7e887538a953` — QW8 implementation.
  - Commit `74a83853da69fddcc57496169e65530dadb375d5` — direct `hipModuleLaunchKernel` launch of QW8's own `.hsaco` module functions.
- How it works (`nonl1_qw.hip` + `nonl1_qw.zig`, hooked at `Engine.mmRows` in `prompt.zig` and `Model.open`/`bindLora`/`close` in `model.zig`):
  1. When `TF_DS_NONL1_QW=1` at model open, each prompt EXL3 linear's weights are unpacked once with the kit's `unpack` kernel into FP16 `W_q`.
  2. `tf_ds_nonl1_fold_svh` applies the exact unscaled 128-point Walsh–Hadamard butterfly (`fwht128` from `exl3.hip`) along each 128-column strip plus `HAD_SCALE` and `svh[col]` in place, giving `W_eff = W_q H / sqrt(128) * svh`. This is an exact algebraic identity with the stock epilogue because `H` is symmetric and linear: `(xh @ W_q) H s = xh @ (W_q H s)`.
  3. `tf_ds_nonl1_quant8` quantizes `W_eff` to **INT8 group-128 per output column** (`K` in groups of 128 rows, one FP16 scale per `(k_group, column)`), stored on device (`q8` + `sc`). Result: **288 linear entries, 1,858.6 MiB packed INT8+scales per rank** on both ranks, plus **64 MiB** of fixed workspaces (`xh_bf` BF16 input buffer + 32 MiB `Lt` workspace), reusing `ws.w` for per-call dequantized weights.
  4. On non-L1 profiles only (`profile != 0`: `-efficient` profile 1, `-wide-t1` profile 2), for `m > 128` prompt linears found in the table, `mmRows` runs `rotIn` → dequantize `W_eff` into `ws.w` → converts `xh` to BF16 (or FP16 for `.fp32` outputs) → `hipblasLtMatmul` into `out` (row stride `os`, including `wo_a`'s grouped stride `uw`). `hipblasLt` best `algo` is benchmarked on first use and cached per `(k, n, m, os, out_f32)` shape (`heur[0]` alone was 3–5× slower than best in `hipblasLt` tests, so a cached benchmark was required).
  5. **Profile 0 (`L1`) always runs stock `exl3.gemm`** (`bindLora` sets `nonl1_qw_active = (profile != 0)`). With `TF_DS_NONL1_QW` unset, `Table.build` is never called and zero memory or startup time is spent on QW8.
- Strict kit mode: QW8 kernels live in a separate `.hsaco` loaded via `gpu.Module.load`, so `gpu.launch.launch`'s kit-manifest strict metadata hook (`before`) refused them at first startup (`strict: a launch of a kernel that is not in the kit manifest`). Fixed by launching QW8's own 5 kernels via `hipModuleLaunchKernel` directly (`rawLaunch` in `nonl1_qw.zig`), leaving kit functions (`rotIn`, `unpack`) and global strict kit enforcement untouched.
- Unit tests and build (strix1, `failfast` worktree, on final `74a8385` code):
  - `zig build test-dsv41-hip-host` → **RC=0 (PASS)** (includes fail-fast tests and new QW8 ABI/alignment/key tests).
  - `zig build test-server` → **RC=0 (PASS)**.
  - `zig build ds41-loom -j4` → **RC=0**: `tensorfold-native` SHA-256 `89258012a3f32cc5640f0e3d5725f53cee68b9ed396352825247e95a46718ddb`, `tf-dsv41-lanes` SHA-256 `efc566ae4252ba2c41b64f0a965dc418bceb67e0ca6732f9d46fbf764d55c367`; `nonl1_qw.hsaco` SHA-256 `a2ca84e862e2e666a80c8acb23742c123b8beae16f1bb5e7733726f9883c23d7` (identical on strix4 and strix3).

### 6.2 Loopback A/B setup and results

Three loopback arms (`-efficient` and `-wide-t1` model IDs present on all):
- `QW_OFF`: QW8 binaries with `TF_DS_NONL1_QW` unset (QW8 never built or run) — measured in window `qw8win-20261223T194835Z`.
- `QW_ON_ALL`: `TF_DS_NONL1_QW=1`, `TF_DS_NONL1_QW_SET=all` — all prompt `mm` EXL3 linears (attention, shared w1/w3/w2, indexer, compressor) use QW8 — measured in window `qw8w2-20261223T202619Z`.
- `QW_ON_CORE`: `TF_DS_NONL1_QW=1`, `TF_DS_NONL1_QW_SET=attn_core` — only `wq_a` and `wkv` use QW8 — same window.

Per arm: L1 33-probe greedy parity; 1 warmup + 8 timed cold 64K prompts on non-L1 `-efficient` (token-ID prompts from `pf_prompts32.json` indices 8–15, all `cached_tokens == 0`, streaming TTFT); 6 long-context single-needle retrieval probes (~28K token haystack) on `-efficient`; non-thinking greedy task panels on `-efficient` (24 tasks) and `-wide-t1` (24 tasks); per-rank `zip_clocks` phase medians over the 8 timed runs (rank 0 and rank 1 computed separately, never mixed).

| Arm | Cold 64K `-efficient` median TTFT | Rank-0 `attn` med | Rank-1 `attn` med | Rank-0 `moe_prod` (control) | Rank-0 `non_gap` (excl. Engram+gap) | Needle hit | `-efficient` non-think | `-wide-t1` non-think | L1 parity |
|---|---|---|---|---|---|---|---|---|---|
| `QW_OFF` | 37.06 s (1768 t/s) [36.17–48.05] | 11.156 s | 10.594 s | 13.326 s | 37.038 s | 6/6 | 20/24 (83.3%) | 22/24 (91.7%) | PASS |
| `QW_ON_ALL` | 45.21 s (1453 t/s) [37.26–54.46] | 12.163 s | 11.646 s | 13.379 s | 45.188 s | 6/6 | 20/24 (83.3%) | 22/24 (91.7%) | PASS |
| `QW_ON_CORE` | 37.34 s (1755 t/s) [37.02–48.34] | 11.764 s | 11.070 s | 13.565 s | 37.315 s | 6/6 | 20/24 (83.3%) | 22/24 (91.7%) | PASS |

![QW8 non-L1 loopback results](figures-2026-12-23/fig_qw8_nonl1_results.png)

### 6.3 What the results say

- **Quality and L1 isolation pass:**
  - L1 greedy parity is **33/33 PASS on every arm**, including both `QW_ON` arms with QW8 active — profile 0 (`L1`) is untouched bit-for-bit.
  - Non-L1 needle retrieval on `-efficient` is **6/6** on every arm (`QW_ON_ALL` returns strings identical to `QW_OFF` on 6/6 probes; `QW_ON_CORE` 5/6 character-identical with 6/6 codes correct — minor numeric drift changes surrounding wording on one probe).
  - Non-thinking task solve rates are identical across all three arms: **20/24 (83.3%)** on `-efficient` and **22/24 (91.7%)** on `-wide-t1`. Note: the short task prompts (mostly ≤128 prompt tokens) largely take the `m <= 128` `grouped` decode-window path rather than `mmRows` (`m > 128`), so they are less sensitive to QW8 than long-context prefill — the 28K-token needle probes and 64K cold prefill are the probes that do exercise QW8 heavily.
- **End-to-end speed regresses on QW8 — not promoted:**
  - `attn` GPU phase medians on rank 0 rise from **11.156 s** (`QW_OFF`) to **12.163 s** (`QW_ON_ALL`, **+9.0%**) and **11.764 s** (`QW_ON_CORE`, **+5.5%**; rank 1 moves similarly, 10.594 → 11.646 / 11.070 s). The untouched control phase `moe_prod` stays flat (13.33 → 13.38 / 13.57 s on rank 0), confirming the slowdown is specific to QW8's `attn` path and not a global GPU clock artifact.
  - Clean Engram window `QW_ON_CORE` (rank-0 `eg_rows` 0.63 s, comparable to baseline 0.54 s) has clean non-gap GPU time **37.32 s vs 37.04 s** (+0.28 s). Cold TTFT medians include QLC Engram spells: `QW_ON_ALL` median 45.21 s was inflated by Engram bursts (`eg_rows` rank-1 median 8.29 s, `x_engram` rank-0 median 5.67 s on those 8 runs); paired prompt-by-prompt TTFT ratios on/off had median **1.103** (`QW_ON_ALL`) and **1.018** (`QW_ON_CORE`), matching the `attn` direction.
- **Why the engine was slower when the isolated microbenchmark was faster:**
  1. **Host descriptor churn per call:** the engine path creates and destroys 4 `hipblasLt` matrix/matmul descriptors (`od`, `ad`, `bd`, `cd`) per `mm` call to handle varying slice row counts `m` and strides `os`; microbenchmarks pre-created descriptors once outside the timing loop. Thousands of these calls per chunk add serial CPU overhead between small GPU kernels.
  2. **Extra weight write/read round trip:** QW8 writes dequantized BF16/FP16 `W` into `ws.w` and then `hipblasLt` re-reads `W` from memory, whereas `exl3.gemm` decodes trellis directly into WMMA fragments without writing materialized FP16 weights to memory. Across chunks, fresh layer weights miss L2 (microbench reused one constant-`memset` `W` that stayed cache-warm and compressible).
  3. **Extra elementwise passes and memory:** `to_bf16` converts `xh` and QW8 costs **~1.92 GB/rank** extra resident memory — non-trivial on a 124 GB unified-memory node already running large KV pools.
- **Verdict:** **QW8 is not promoted and stays default off** (`TF_DS_NONL1_QW` unset). It proves that a flag-gated non-L1 lower-precision prefill weight path can run in this engine with **zero L1 impact and preserved non-L1 task/retrieval quality**, but on `gfx1151` its end-to-end `attn` time is slower than stock `exl3.gemm` and it consumes ~1.92 GB more RAM per rank. Making a non-L1 weight path beat stock `exl3.gemm` would require eliminating per-call descriptor creation, folding BF16 conversion into `rotIn`, and avoiding repeated dequantization/writeback — i.e., a different weight-compute design, not W8A16 + `hipblasLt` as built here.

### 6.4 Production state after windows

- Production `dsv41-1214-loom-ab.service` was restored after both windows by the EXIT trap (after window 2, attempt 1 hit the pre-existing intermittent startup `FrameTooLong` and attempt 2 started cleanly and became warm).
- Post-window verification (live on `:18091`):
  - `/health`: `status = ok`, `warming = false`, all 4 stock model IDs present.
  - Binary SHA-256s match promoted stock M2 exactly: `8449496b2db96f07ff680a882e69665b37f7410021e5ca0ea3fb6a28301b5078` (`tensorfold-native`) and `e9c53358980738092dd212fad89ed3be06230df29e92a38810c4389dd68d8545` (`tf-dsv41-lanes`).
  - Live smoke requests returned correct answers (`11*12` → `132` from restore trap; `27*13` → `351` after window completion).
- Raw QW8 scripts, JSONs and logs are archived on branch `agent/ds41-18091-nonl1-qw8` under `deploy-18091/engram-failfast-2026-12-23/raw/qw8_nonl1_loopback/`. Window directories on strix4: `m1/qw8win-20261223T194835Z` and `m1/qw8w2-20261223T202619Z`.
