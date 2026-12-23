# DS41 1214 — M2 WMMA Prefill Kernel & Stage A P1 Economics Results (2026-12-23)

Companion documents: `DS41-Engine-Band-Map-and-Improvements-2026-12-23.md` (architecture / band map / milestone plan) and `DS41-1214-TinyERC3-and-Loop-Ablation-Implementation-Plan-2026-12-22.md` (pre-registered economics & ablation plan, especially §8.3 and §8.5).

## 0. Current production and staged state (verified)

| Item | State |
|---|---|
| Production unit | `dsv41-1214-loom-ab.service` on `strix4:18091` (+ rank 1 on `strix3`), **active**, `/health` `status=ok`, `warming=false`, all 4 model IDs listed |
| Production binaries (M1, promoted earlier) | Unchanged in `$ROOT`: `tensorfold-native` `2302399fc213247caecba05781452ca87f9592286e33a61ee32f589722a4ebfb`, `tf-dsv41-lanes` `6effc76a5a6025e0b37a1bed35328ead8f76a7d2b8289f68b03ec8849a921337` (verified identical on strix4 and strix3 after window restore) |
| Production default model | Still `L1` (`dsv41-1214-loom-ab`); `-efficient` (L2 TinyERC3), `-wide-t1` (L3), `-max` (L4) remain request-addressable profiles |
| M2 candidate binaries | Staged on **both** nodes at `~/loom/sched-20261220/bin-m2/` via atomic rename: `tensorfold-native` `8449496b2db96f07ff680a882e69665b37f7410021e5ca0ea3fb6a28301b5078`, `tf-dsv41-lanes` `e9c53358980738092dd212fad89ed3be06230df29e92a38810c4389dd68d8545` |
| M2 candidate git / remotes | Kit commit `f151de1c86afaaefa4fc846ea8dec7cb6ecdae6a`; branch `agent/ds41-18091-m2-wmma-prefill` pushed to GitLab (`gitlab.beebrox.com/beebrox_ai/loom-ds41`) and GitHub (`BeebroxAI/loom-ds41`) |
| M2 promotion to production | **Not promoted** — awaiting approval. Can be applied in a single restart (optionally combined with `TF_DS_ENABLE_LOOP_MAX=0`, see §3.5). Rollback = restore the two M1 binaries in `$ROOT` (never overwritten during M2 verification) |

## 1. What M2 changed (scope and boundaries)

- **Only** prompt/prefill Engram dense GEMM `dense_f16_mm` (`W` FP16, activation BF16/FP16) in `kernels/dense_f16.hip` was replaced with a gfx1151 **FP16 WMMA kernel** (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, FP32 accumulation).
  - Tile: 128×128 output per block; **256 threads = 8 waves**, each wave computes 32×64 outputs (8 WMMA tiles).
  - LDS: double-buffered `K=32` tiles with `lds_ld=40` halves (80 B row stride, 16 B aligned), `2 × (128×40 + 128×40) × 2 B = 40,960 B` (40 KiB) LDS per block.
  - Pipeline: global loads prefetched into registers before compute; LDS-only barrier (`lgkmcnt(0)` + `s_barrier`) separates LDS producer/consumer reuse; linear block swizzle visits row tiles first so adjacent blocks reuse weight column strips in cache.
  - Accuracy contract: weights remain FP16 (exact); BF16 activations cast to FP16 (**exact** for FP16-normal BF16 values — BF16 has 8 mantissa bits vs FP16's 10+1; only sub-FP16-min-normal exponents would round, which do not occur in Engram BF16 activations); FP32 accumulation order differs from scalar FMA.
- **Untouched:** decode path `dense_f16_mv` (rows 1 and 2–12 `dense_window`), DSpark draft graph, verify loop, LoRA kernels, attention/MoE, TP2 collectives. `build/ds41.hsaco` verified **byte-identical** to baseline (`sha256 1337128c17dda77ce8e36899cd0a063e9fb262f78de302c4d810958833f8acf2`).
- Rebuilt `decode.hsaco` (`sha256 a2d1741b730a3b15610114271989017c2762b8e664e4d088db07734c6d1bc8e7`) with exact Makefile `hipcc` flags on strix1 CPU and embedded into both `ds41-loom` executables. Decoding kernels and Zig host logic unchanged.

## 2. M2 verification and measured performance

### 2.1 Standalone kernel microbenchmark on strix1 local GPU (gfx1151, `m2-lab/bench_mm2`, never run on pair)

| Shape (`M × N × K`) | Output | Old scalar kernel | M2 WMMA kernel | Speedup | Numerics vs FP64/scalar |
|---|---|---:|---:|---:|---|
| 1024 × 25600 × 3072 (Engram `wkv` width) | F32 | 21.884 ms (7.4 TF/s) | **5.316 ms (30.3 TF/s)** | **4.12×** | `relL2` 8.17e-6, sample `max_rel` 0.0, 0 nonfinite |
| 1024 × 25600 × 3072 | BF16 | 21.846 ms (7.4 TF/s) | **5.119 ms (31.5 TF/s)** | **4.27×** | BF16 exact 99.63%, `relL2` 2.01e-4 (sum-order ulp on output rounding) |
| 1025 × 25600 × 3072 (ragged rows +1) | F32 | 24.847 ms (6.5 TF/s) | **5.666 ms (28.5 TF/s)** | **4.39×** | `relL2` 8.17e-6, sample `max_rel` 0.0 |
| 513 × 25600 × 3072 (partial 128-tile) | F32 | 16.314 ms (4.9 TF/s) | **3.112 ms (25.9 TF/s)** | **5.24×** | `relL2` 8.18e-6, sample `max_rel` 0.0 |
| 200 × 25600 × 3072 (short prompt) | F32 | 9.180 ms (3.4 TF/s) | **1.581 ms (19.9 TF/s)** | **5.81×** | `relL2` 8.07e-6, sample `max_rel` 0.0 |
| 256 × 512 × 5120 (projection slice) | BF16 | 0.479 ms (2.8 TF/s) | **0.141 ms (9.5 TF/s)** | **3.39×** | BF16 exact 99.35%, `relL2` 2.53e-4 |
| 1024 × 512 × 5120 | BF16 | 0.778 ms (6.9 TF/s) | **0.259 ms (20.7 TF/s)** | **3.00×** | BF16 exact 99.39%, `relL2` 2.61e-4 |

Standalone benchmark machine is **strix1** (its own gfx1151 GPU), not the serving pair — on the pair the entire prompt forward must still run other GEMMs (attention projections, MoE experts, LM head), collective all-reduces, and Engram gather, which is why pair-level prefill speedup is lower than the isolated GEMM speedup (Amdahl's law).

### 2.2 Embedded-module load & numerical check on strix1 local GPU

Loaded `dense_f16_mm` directly out of the rebuilt `build/decode.hsaco` via `hipModuleLoad` (not the bench copy), verifying the exact code object shipped in `ds41-loom`:

- `rows=1024`: 5.432 ms (29.7 TF/s), sample max relative error vs FP64 = 2.10e-5, mean 3.97e-6.
- `rows=129` (1+128 edge): 2.268 ms at 257 rows (17.8 TF/s), 1.526 ms at 129 rows (13.3 TF/s); sample max relative error 1.42e-5 / 1.77e-5 (F32 bit-identical at all 512 sampled points).

### 2.3 Pair prefill A/B on loopback `127.0.0.1:18143` (same machine, back-to-back, cold cache)

Measured after Stage A finished, in a single clean pair window with zero external traffic (`TF_DS_INTERACTIVE=0`, `cache_prompt:false`, `draft:true`, `max_tokens=4`, `temperature=0`, 2 warmups + 5 timed reps, median reported). Prompt documents are Loom standard real-text corpora (`doc_2000.txt` prefix → 2,132 tokens; `doc_32000.txt` 40k-char slice → 8,940 tokens; `doc_32000.txt` 142k-char slice → 32,242 tokens).

| Document (exact prompt tokens) | M1 promoted prefill (`engine_prefill_tps` median) | M2 candidate (`engine_prefill_tps` median) | Engine prefill speedup | Median TTFT (`prompt_tokens/TTFT`) M1 → M2 | TTFT reduction |
|---|---:|---:|---:|---:|---:|
| ~1K (`2,132` tok) | 1,349.8 tok/s (1.580 s prefill) | **1,516.6 tok/s** (1.406 s) | **+12.35%** | 1,348.1 → **1,514.5 tok/s** | 1.581 s → 1.408 s (**−10.9%**) |
| ~8K (`8,940` tok) | 11,908.4 tok/s (0.751 s prefill) | **13,390.7 tok/s** (0.668 s) | **+12.45%** | 11,868.9 → **13,354.3 tok/s** | 0.753 s → 0.669 s (**−11.2%**) |
| ~32K (`32,242` tok) | 27,639.9 tok/s (1.167 s prefill) | **31,602.1 tok/s** (1.020 s) | **+14.36%** | 27,546.9 → **31,486.4 tok/s** | 1.170 s → 1.024 s (**−12.5%**) |

M2 runs were tight (e.g. 32K TTFT tok/s runs `[31454, 31511, 31486, 31598, 31448]`). M1's 8K sample had one 9,206 tok/s outlier; median is robust to it. `engine_prefill_tps` (from server `tensorfold` metadata) and `prompt_tokens/TTFT` agree within 0.4%.

### 2.4 Correctness gates on M2 candidate (loopback)

- **L1 greedy token-hash parity: PASS — 33/33 probes bit-exact** (`{"checked": 33, "mismatches": [], "verdict": "PASS"}`) against pre-upgrade L1 hashes (8 × 4K-context prompts plus draft/native/short prompt set). Despite FP16 WMMA rounding-order differences, zero greedy tokens changed on L1.
- **4-model smoke: PASS** — all four model IDs (`dsv41-1214-loom-ab`, `-efficient`, `-wide-t1`, `-max`) returned `finish_reason=stop` coherent outputs.
- **SMU check:** 0 `SMU: No response` kernel events on strix4 and strix3 before and during the window. One operational note: the first restore sequence left loopback unit `dsv41-m2-cand.service` running until its exit trap stopped it (fixed in repo script `tools-m1/m2_window.sh`, commit `f151de1c`); production was verified `active`/`warming=false` on M1 hashes afterwards.

## 3. Stage A economics — P1 screen (C1, DSpark on, thinking ON `reasoning_effort=75`)

### 3.1 Scope and honesty boundary (what was and was not run)

- **Ran:** the 48-task **P1** panel on all 4 resident profiles in one server process (no profile-switch restarts): `L1` (`dsv41-1214-loom-ab`, Stock), `L2` (`-efficient`, TinyERC3), `L3` (`-wide-t1`, Mixture88 wide LoRA at `T=1` Same-LoRA control), `L4` (`-max`, wide LoRA with recurrence `T=2`), `draft=True`, `thinking` ON (`reasoning_effort=75`), `max_tokens=8192`, `temperature=0`, `cache_prompt=False`, 4 rotating quartets (ABBA/rotated order so thermal/NVMe drift is spread across arms). Ran on live `:18091` **without** stopping production.
- **Not run yet (explicit plan §8.3 / §8.4 remaining items):** Block-B second P1 interleaved repeat, P2 (64 GPQA hard science) and P3 (multi-turn tool-agent) panels (planned ~8–10 GPU-h total Stage A), C4 concurrent-4 batch scenario, and a fresh same-window measurement of the *old L2 TinyERC1 pilot* (already replaced by TinyERC3 in M1). Conclusions below are therefore **Stage A P1 screen results**, not final multi-panel Stage B confirmation.

### 3.2 Data hygiene (contamination guard)

- Total requests: **198**; final task slots: **192** (48 × 4); extra retries: **6** (L1: 1, L2: 4, L3: 0, L4: 1).
- Guard checked `/health` + `/metrics` deltas (external connections, `waiting>0`, overlapping non-own decode completions) around every attempt and retried any contaminated attempt (max 2 retries).
- **Result: 48/48 tasks are clean (uncontaminated) on ALL four arms simultaneously** (`common clean N = 48` for every pairwise comparison), **0 contaminated final rows**, **0 errors**, **0 cap-hit (`length`) tasks**, pair GPU power (`amdgpu` PPT on strix4 + strix3, mean idle ~253 W) integrated per task, joule data present for 48/48 tasks on every arm.

### 3.3 Primary metrics on the identical 48 common clean tasks

`Wall s / solved = sum(wall_s over all 48 tasks including unsolved) / solved_count`. `GPU J / solved` likewise includes unsolved tasks in numerator (per plan §8.2 anti-gaming rule).

| Arm (profile) | Adapter | Solve | Solved / 48 | Cap-hit | Mean tokens/task | Wall s / solved | GPU J / solved | Median task Wall | Median task GPU J | Weighted DSpark accept | Target layers / verify round |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 (`loom-ab`) | none (Stock) | 93.75% (45) | 45 | 0% | 187.5 | 3.019 s | 715.1 J | **1.558 s** | 356 J | 70.25% | 40 |
| L2 (`-efficient`) | TinyERC3 (`T=1`) | 93.75% (45) | 45 | 0% | 169.4 (−9.6%) | **2.782 s** | **666.8 J** | 1.613 s | 355 J | 70.74% | 40 |
| L3 (`-wide-t1`) | Mixture88 wide (`T=1`) | **95.83%** (46) | 46 | 0% | **153.8 (−18.0%)** | **2.523 s** | **585.0 J** | 1.611 s | **346 J** | **71.55%** | 40 |
| L4 (`-max`) | Mixture88 wide (`T=2`) | 93.75% (45) | 45 | 0% | 132.8 (−29.2%) | 2.956 s | 692.3 J | **2.036 s** | **454 J** | 68.39% | **52** |

Idle-subtracted sensitivity (mean idle ~252.9 W subtracted) is also reported in `stageA_p1_think75_summary.md`; primary metrics above are gross pair joules.

### 3.4 Timing and mechanism decomposition (why aggregate and per-task tests differ)

Per-token execution speed is **not** improved by any LoRA here — L1, L2, and L3 all decode at nearly identical effective speed:

| Arm | Mean prefill s / task | Mean decode s / task | Effective decode tok/s (tokens ÷ decode_s) | Avg ms / generated decode token | p50 TTFT | p95 TTFT |
|---|---:|---:|---:|---:|---:|---:|
| L1 | 0.300 | 2.519 | 74.5 | 13.43 ms | 290.3 ms | 361.0 ms |
| L2 (TinyERC3) | 0.302 | 2.292 | 73.9 | 13.53 ms | 293.3 ms | 362.6 ms |
| L3 (`wide-t1`) | 0.307 | 2.097 | 73.3 | 13.64 ms | 295.8 ms | 373.5 ms |
| L4 (`max`) | 0.393 | 2.365 | **56.1** | **17.82 ms (+32.7% vs L1)** | **382.2 ms** | 473.1 ms |

Paired statistical checks (plan §8.5 #2) on the 48 common tasks — Δ = arm − ref on paired per-task quantities vs ratio-of-sums (negative Δ% favors arm):

| Comparison (arm vs ref) | Solve Δ (McNemar b ref-only / c arm-only) | Paired 48-task McNemar / net lost | Wall/s ratio-of-sums Δ [95% bootstrap CI] | J/s ratio-of-sums Δ [95% bootstrap CI] | Paired per-task Wall sign (faster/slower) & p | Median paired per-task Wall Δ |
|---|---|---|---|---|---|---|
| **L2 TinyERC3 vs L1** | 0 pp (0 / 0) | Same 45 solved tasks; non-inferior | **−7.85%** [−22.83%, +12.38%] | **−6.76%** [−23.16%, +17.05%] | **14 faster / 34 slower** (**p = 0.0055**, worse) | **+0.023 s** (+0.055 s on medians) |
| **L3 wide-t1 vs L1** | +2.08 pp (0 / 1) | Passes 48-task non-inferiority rule (≤2 net lost, ≥−4 pp) | **−16.44%** [−28.79%, +1.71%] | **−18.19%** [−31.20%, +2.77%] | 20 faster / 28 slower (p = 0.31, ns) | +0.063 s (medians 1.611 vs 1.558 s) |
| **L4 max vs L3 (its own LoRA at T=1)** | −2.08 pp (0 / 1) | L4 does not beat L3 | **+17.19%** [+5.64%, +32.93%] (worse) | **+18.34%** [+5.26%, +36.35%] (worse) | L4 slower on typical task too (med 2.036 vs 1.611 s) | (L4 vs L1: 6 faster / 42 slower, p < 0.0001) |
| **L4 max vs L1** | 0 pp (1 / 1) | Tie on solve | −2.08% [−22.93%, +29.52%] | −3.19% [−25.62%, +34.75%] | 6 faster / 42 slower (p < 0.0001, worse) | +0.337 s |

**Mechanism findings (supported by per-task data):**

1. **L2 TinyERC3's aggregate win comes from the heavy-thinking tail, not from being faster per task.** On the top-3 longest L1 thinking runs, TinyERC3 cuts huge token budgets (`p15`: 26.39 s / 1,665 tok → 13.91 s / 942 tok; `p14`: 10.98 s → 6.25 s). Those three L1 outliers account for 53.5 s of L1's 135.9 s total wall; excluding those 3 tasks, L2's total wall is **higher** than L1's (89.7 s vs 82.4 s). Solve set is identical to L1 (same 45 solved). Its benefit is real tail-thinking risk reduction on this panel, at the cost of slightly longer thinking on typical easy tasks.
2. **L3 (`wide-t1` — same wide LoRA without recurrence) cuts thinking tokens by −18.0% vs L1 while keeping decode tok/s within ~1.6% and slightly improving solve (+1 task).** It has the best absolute `Wall/solved` (2.523 s) and `J/solved` (585.0 J), median task GPU joules (346 J vs 356 J L1), and the highest DSpark acceptance (71.55%). However, paired per-task wall time is not significantly different from L1 (sign p = 0.31), and bootstrap CIs on ratio-of-sums savings barely cross 0. It is the strongest LoRA candidate to carry into Stage B P2/P3 confirmation — and it proves **the wide LoRA weights carry the signal, not the recurrence**.
3. **L4 recurrence (`T=2`) is confirmed counterproductive.** It evaluates **52 target layers per verify round instead of 40** (`+30%` layer passes), slows decode by **+32.7% per generated token** (17.82 vs 13.43 ms), drops DSpark acceptance to **68.39%** (vs 71.55% for L3 on the same weights at `T=1`), raises p50 TTFT to **382 ms** (from ~290–296 ms on L1/L2/L3 — bigger multi-row graph/verify pass), and cuts mean thinking tokens only partially (132.8 vs 153.8 on L3). Its median task takes **2.036 s** vs L3's 1.611 s. This matches the pre-registered expectation in plan §8.5 (mixture88 `T=2` NLL gain +0.021 nats does not translate into task lift that pays for recurrence compute).

### 3.5 Pre-registered decision rules (plan §8.5) and recommended production posture

- **L4 Looping — REJECTED / do not retain in default production:**
  - Pre-registered retention rule: *"L4 is retained/promoted only if L4 beats L3 on `wall_s/solved` or `j/solved`."* L4 loses on **both**, by +17.2% and +18.3% with 95% CIs excluding 0, and solves fewer tasks. Pre-registered prediction confirmed.
  - Plan §8.5 explicitly recommends: when L4 loses to L3, **default production to `L1`/`L2` and disable `L4` in routine serving via `TF_DS_ENABLE_LOOP_MAX=0`** (saves ~1.5+ GB weights/rings/graph banks and removes the non-stock fingerprint). Keeping L3 (`-wide-t1`) opt-in for further Stage B is possible, or both loop/wide can be kept branch-only. Recommend setting `TF_DS_ENABLE_LOOP_MAX=0` at the same restart used for M2 promotion so strix3 experiences **one** restart (reduces SMU wedge exposure window).
- **L2 TinyERC3 — keep published as opt-in `-efficient` (current M1 posture); do NOT switch default model to it yet:**
  - Versus Stock L1, it meets the 48-task P1 screen point-estimate conditions (`−7.85%` Wall/s, `−6.76%` J/s ≥5% gains, 0 net lost tasks vs ≤2 allowed, same solve set). However: (a) bootstrap CIs on ratio-of-sums include 0 and per-task paired sign test is negative (`p=0.0055`); (b) plan §8.5 explicitly says 48-task P1 non-inferiority must be **confirmed on larger P2/P3 before promotion** and cross-checked vs old L2 pilot with L1 bridge; and (c) plan's own fallback rule states: *"do not force it as the only default — keep `dsv41-1214-loom-ab` (`L1`) as production default and publish TinyERC3 alongside as `-efficient` (per-request opt-in)"* — which is **exactly M1's current production configuration**.
- **M2 WMMA prefill — recommend PROMOTE:**
  - Clear, low-variance **+12.3% to +14.4% prefill throughput improvement** on real-text ~2K / ~9K / ~32K prompts (directly attacks the ~12K tok/s 8K and ~27.6K tok/s 32K bands), **zero change to decode path**, **33/33 exact L1 greedy token hashes**, all 4 model IDs clean, and production `$ROOT` M1 binaries untouched for instant 2-binary rollback.
  - Note Engram `wkv` is one component of prefill (alongside MoE/attention), so further prefill gains require M2 follow-ups on the next largest prefill kernels (candidate next milestone; measure band saturation after M2 lands).

## 4. Artifacts and traceability

- Raw Stage A data & self-contained archive: `~/AI-Takeover_NC/strix1/DS41/DS41_1214/tiny3-abl-20261223T0137Z/` (contains raw JSONL, summary MD/JSON, `stageA_analysis.txt`, `m2/` prefill JSON + parity/smoke logs, `econ_eval.py`, `prefill_bench.py`, `analyze_stageA.py`, `m2_window.sh`, full `git format-patch` series, and `BINARY_AND_COMMIT_SHAS.txt`).
- Kit worktree commits (`tiny3-abl-kit`):
  - `b4a65a9` M1 TinyERC3 + L3 wide-t1 + gates
  - `b2d0579` mixed-verify profile-2 fix
  - `6b97a19` rescore / warm-bank graph check / idle_pair_w
  - `feb1642` M2 WMMA `dense_f16_mm` + prefill A/B harness
  - `f151de1c` M2 window script candidate-stop cleanup + paired sign/bootstrap analysis
- Public repo branches (`loom-ds41`):
  - `agent/ds41-18091-m1-tinyerc3-wide-t1` (promoted M1, recorded earlier on GitLab + GitHub)
  - `agent/ds41-18091-m2-wmma-prefill` (this M2 kernel + eval harness + results docs, pushed to GitLab + GitHub)
- Pair paths: M2 binaries staged in `~/loom/sched-20261220/bin-m2/` on strix4 & strix3; raw M2 window dir on strix4 `~/loom/sched-20261220/m1/m2win-20261223T012519Z/`; Stage A outputs on strix4 `~/loom/sched-20261220/stageA/`.
