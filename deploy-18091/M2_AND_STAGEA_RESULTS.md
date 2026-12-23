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
| M2 promotion to production | **PROMOTED 2026-12-23 03:15 CET** (see §6) after recovering strix4 from an SMU GPU wedge. Running `/proc/PID/exe` hashes on both ranks verified equal to M2 (`8449496b…` / `e9c53358…`); `TF_DS_ENABLE_LOOP_MAX` left unchanged (`-max` still available) |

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

*(Run-to-run note: re-running `bench_mm2` on strix1's GPU on a second pass measured `4.23–4.36×` at 1024×25600×3072 and up to `5.74–5.81×` on the short/ragged shapes — a ±3–5% variation from strix1 GPU clock/boost state. Figure 4B runs `bench_mm2` fresh at chart-generation time, so its exact decimal labels can differ slightly from this first-pass table; the relative conclusion is identical.)*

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

![M2 prefill speedup and isolated kernel microbenchmark](figures-2026-12-23/fig4_m2_prefill_speedup.png)

*(Figure 4: left — measured pair cold prefill throughput on loopback; right — isolated `dense_f16_mm` kernel throughput on strix1 gfx1151. The kernel speedup is 3.0–5.7× while whole-model prefill gains are +12–14% because MoE, attention, collectives, head and non-WMMA GEMMs still take most of prompt wall time.)*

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

![Stage A quality vs wall-time trade-off and effective decode throughput](figures-2026-12-23/fig1_economics_tradeoff.png)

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

![Per-task wall-time ECDF and tail task comparison](figures-2026-12-23/fig3_per_task_wall_ecdf.png)

*(Figure 3 makes the L2 story visually obvious: on the 34 ordinary tasks in the left body of the ECDF, L2 (green dashed) tracks slightly to the right of L1 (blue). L2's mean drops below L1 only because of the far-right tail — `p15` 26.4 s → 13.9 s and `p14` 11.0 s → 6.3 s on Panel B.)*

### 3.5 Pre-registered decision rules (plan §8.5) and recommended production posture

- **L4 Looping — REJECTED / do not retain in default production:**
  - Pre-registered retention rule: *"L4 is retained/promoted only if L4 beats L3 on `wall_s/solved` or `j/solved`."* L4 loses on **both**, by +17.2% and +18.3% with 95% CIs excluding 0, and solves fewer tasks. Pre-registered prediction confirmed.
  - Plan §8.5 explicitly recommends: when L4 loses to L3, **default production to `L1`/`L2` and disable `L4` in routine serving via `TF_DS_ENABLE_LOOP_MAX=0`** (saves ~1.5+ GB weights/rings/graph banks and removes the non-stock fingerprint). Keeping L3 (`-wide-t1`) opt-in for further Stage B is possible, or both loop/wide can be kept branch-only. Recommend setting `TF_DS_ENABLE_LOOP_MAX=0` at the same restart used for M2 promotion so strix3 experiences **one** restart (reduces SMU wedge exposure window).
- **L2 TinyERC3 — keep published as opt-in `-efficient` (current M1 posture); do NOT switch default model to it yet:**
  - Versus Stock L1, it meets the 48-task P1 screen point-estimate conditions (`−7.85%` Wall/s, `−6.76%` J/s ≥5% gains, 0 net lost tasks vs ≤2 allowed, same solve set). However: (a) bootstrap CIs on ratio-of-sums include 0 and per-task paired sign test is negative (`p=0.0055`); (b) plan §8.5 explicitly says 48-task P1 non-inferiority must be **confirmed on larger P2/P3 before promotion** and cross-checked vs old L2 pilot with L1 bridge; and (c) plan's own fallback rule states: *"do not force it as the only default — keep `dsv41-1214-loom-ab` (`L1`) as production default and publish TinyERC3 alongside as `-efficient` (per-request opt-in)"* — which is **exactly M1's current production configuration**.
- **M2 WMMA prefill — recommend PROMOTE:**
  - Clear, low-variance **+12.3% to +14.4% prefill throughput improvement** on real-text ~2K / ~9K / ~32K prompts (directly attacks the ~12K tok/s 8K and ~27.6K tok/s 32K bands), **zero change to decode path**, **33/33 exact L1 greedy token hashes**, all 4 model IDs clean, and production `$ROOT` M1 binaries untouched for instant 2-binary rollback.
  - Note Engram `wkv` is one component of prefill (alongside MoE/attention), so further prefill gains require M2 follow-ups on the next largest prefill kernels (candidate next milestone; measure band saturation after M2 lands).

## 4. L4 deep-dive: what is the issue with L4 — and is L4 implemented wrong?

**Short answer: L4's code executes its intended `T=2` schedule faithfully — we did not find a KV-cache, graph, LoRA-scale or re-entry math corruption. The problem is architectural and statistical, plus a checkpoint-scope mismatch:**
1. L4 executes the **52-visit depth-2 schedule** of a checkpoint whose `loop.json` declares **`passes: 3`** (trained with **two** learned entry gates, `entry.p1` and `entry.p2`); our engine **only ever runs `entry.p1` and two core passes** (`entry.p2` is loaded for shape validation and discarded).
2. L4 puts the recurrence in the **expensive target model** while keeping the **fast non-LoRA, non-recurrent DSpark drafter unchanged**. The target pays **+31% milliseconds per verify round**, and speculative verification therefore **cannot amortize that cost**: DSpark yields **no extra tokens per verify round** on L4 (in fact slightly fewer net committed tokens per round than L3).
3. The recurrence cuts total thinking length by **−13.7% vs L3** (132.8 vs 153.8 tokens), which is far too small to pay for **+30.6% more wall time per output token** (`17.86` vs `13.68` ms/output token) — and it did not solve more tasks (45 vs 46 on L3).

### 4.1 Exact layer schedule L3 vs L4 (verified in `depth.zig`, `round.zig`, `model.zig`, `lora.zig`)

```mermaid
flowchart LR
  subgraph L3["L3 (-wide-t1): 40 visits / round — same LoRA weights as L4"]
    direction LR
    A1["L0–23<br/>(base)"] --> B1["L24–35 ONCE<br/>(wide LoRA)"]
    B1 --> C1["L36–37<br/>(coda LoRA)"]
    C1 --> D1["L38–39 + taps<br/>(37,38,39)"]
  end
  subgraph L4["L4 (-max): 52 visits / round — T=2, two core passes"]
    direction LR
    A2["L0–23<br/>(base)"] --> S["ws.save anchor<br/>at step 24"]
    S --> B2["L24–35 pass 1<br/>(wide LoRA)"]
    B2 --> E["ws.enter: entry.p1<br/>blend + restore pre_lag"]
    E --> R["L24–35 pass 2<br/>(wide LoRA, loop_rings)"]
    R --> C2["L36–37<br/>(coda LoRA, once)"]
    C2 --> D2["L38–39 + taps<br/>(37,38,39)"]
  end
  P2["Unused weights in checkpoint:<br/>entry.p2 (trained gate for pass 2 → pass 3)<br/>loop.json declares passes: 3"]
  E -.-> P2
```

- `depth.zig` hardcodes `first = 24`, `coda = 36`, `extra = 12`; `stop(0, 40, true) = 52` and `at()` maps steps `24–35` to physical layers `24–35` (pass 1, `.save` at 24) and steps `36–47` to physical layers `24–35` (`visit.layer = step - 12`, `.repeat = true`, `.enter` at 36). Steps `48–51` map to physical layers `36–39` with `.repeat = false`.
- `lora.zig` applies LoRA on layers **24–37** (`first = 24`, `end = 38` → `li in [24, 38)`), matching `loop.json` (`core.layers` 24–35, `adapters.coda.layers = [36, 37]`). All 8 targets load (`wq_a, wkv, wq_b, wo_b, shexp_w1/w2/w3, wo_a`).
- LoRA scale is **exactly 2.0**: `adapter_config.json` has `rank = 16, alpha = 32.0` (`alpha/r = 2.0`) and `loop.json` has `"lora_scale": 2.0`; `kernels/lora.hip:60` multiplies `z` by `2.0f` (trainer scale 2, not `2/rank`). Verified — **no scale bug**.
- Same LoRA factors are used on both core visits (`lora.zig:1-2` header comment — Mixture88 shares core factors across visits and uses the learned entry in between). This is **checkpoint design**, not a missing second set of weights.

### 4.2 Audit of the suspected failure points (what we checked in source and why it is correct)

| Suspected failure point | What the code actually does | Verdict |
|---|---|---|
| **Re-entry math wrong?** | `workspace.hip` implements the manifest's exact formula: `state = a + tanh(gs) * (matched - a) + gm * delta` where `a` = saved BF16 anchor, `matched = rms_norm(s) * (rms(a)/rms(rms_norm(s)))` (`rms_match`, `workspace_norm` ratio `ra/rn`), `delta` = low-rank projection of `concat[rms_norm(s), rms_norm(a)]` through `A^T` (`pair @ A` then `@ B`), `gs` passed through `tanhf`, `gm` un-tanh'd — byte-for-byte the formula in `loop.json["entry"]` (`src/exl3_mlx/loop.py:entry_apply`). | **Correct math** (unit-checked on HIP earlier) |
| **`pre_lag` (hyper-connection lag) mishandled?** | `workspace_save` stores F32 `pre[row]` into `lag`; `workspace_norm` writes `pre[row] = lag[row]` before pass 2. `round.zig` flushes `hcPost` and joins side/prefetch work **before** `.save`/`.enter` so saved `h` includes the preceding MoE gather (comment: *"Both visits require the materialized HC post, not the pending gathered FFN contribution"*). | **Correct** |
| **Pass 2 corrupts KV cache of pass 1?** | `model.zig:654-662` allocates **separate** GPU ring buffers (`loop_rings[24..36]`) for repeat visits, indexed by per-token window slot `wslot` (`round.zig:1214` passes `loop_rings` only when `visit.repeat`). Pass 1 uses `rings[24..35]`; pass 2 uses `loop_rings[24..35]`. Rejected draft positions are naturally overwritten because ring rows are addressed by token position (`wslot`). | **Correct — separate KV windows per pass** |
| **Repeated layers corrupt compressed long-context KV?** | Explicit load-time assertion `model.zig:450`: every compressed `kv_sources` layer must satisfy `li < depth.first` (24). Compressed latent sources come from pre-core layers (e.g. layer 20), never from looped layers 24–35. Layers 24/28/32 re-run their own sparse index selection per visit (`round.zig:1212` comment), which costs extra indexer compute on pass 2 but is intentional for fresh hidden states. | **Correct by invariant** |
| **DSpark taps read wrong pass / wrong layers?** | `config.zig:301` enforces `dspark_taps == [37, 38, 39]`; `model.zig:451` refuses any tap `< depth.coda` (36). Tap layers 37–39 run **after** re-entry and are never in `visit.repeat` (`visit.repeat` only for physical layers 24–35), so both prefill and round paths tap once on final pass-2 hidden states. | **Correct — drafter sees final pass** |
| **L3 accidentally reuses L4's 52-layer HIP graph or skips wide LoRA?** | Separate graph banks: `t1_wide_graphs` for profile 2 (`L3`) vs `recurrent_graphs` for profile 3 (`L4`) (`model.zig:1176-1186`); Stage A reported L3 `target_layers_per_round = 40`, L4 `= 52`, `graphs.captured = 0` (already warm) and L3 uses `adapter.recurrent() == true` so all 8 LoRA targets and shared-expert path run identically to L4 (only `lora_schedule` differs). | **Clean Same-LoRA control** |
| **Mixed-profile concurrency cross-talk during Stage A?** | `bindLora(profile)` sets `e.lora` and `e.lora_schedule = (profile == 3)` and `defer unbindLora()` around each fill (`model.zig:1189-1197`); Stage A ran **serial C1** on one arm at a time (`live.connections = 1` on clean attempts), so no concurrent mixed windows existed. | **Not a factor in Stage A** |

### 4.3 The three real structural reasons L4 loses

**(1) Off-spec `passes` count relative to the checkpoint (`passes: 3` in manifest, `T=2` executed):**
- `loop.json` declares `"passes": 3`, `"source": {"source": ".../loop-v2-wide/full/pilot/ckpt/step-000128/loop", "step": 128}` and `entry.safetensors` contains 8 tensors (`entry.p1.{a,b,gs,gm}` and `entry.p2.{a,b,gs,gm}`).
- `workspace.zig:50-52` explicitly loads only `entry.p1` and discards `p2`:
  `_ = try Entry.read(&file, "entry.p2."); // validated, not used at depth two`.
- So our L4 is a **depth-2 truncation of a depth-3 pilot adapter**. However, adding a third pass is **not** a promising fix for serving economics: plan §8.3/line 323 estimates `T=3` needs **64 layer visits/round** (L24–35 three times, `save` at 24 and `enter` at 36 and 48, with `entry.p2` on the second re-entry). At 64 visits, target verify time per round scales roughly proportionally with layer count — from 44.5 ms at 40 visits to ~75–80 ms at 64 visits (~1.75× L1 per round). Unless 3 passes suddenly solves substantially more hard tasks than 2 passes (on which it already lost to 1 pass), T=3 makes Wall/s and J/s **worse**, not better.

**(2) The drafter does not share L4's depth — so recurrence is verified at full target price with zero speculative amortization:**
- Measured from `rounds_by_rows` and `draft_ms` timers across all 48 tasks per arm:

| Arm | Verify rounds (48 tasks) | Target ms / verify round | Draft ms / round (DSpark model) | Target + draft ms / round | Accepted draft tok / round | Committed tok / round (incl. +1 bonus) | Effective decode tok/s from timers |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 | 2,464 | 44.51 | 4.64 | 49.14 | 2.648 | 3.653 | 74.3 |
| L2 TinyERC3 | 2,204 | 45.37 | 4.65 | 50.01 | 2.684 | 3.689 | 73.8 |
| L3 `wide-t1` | 1,945 | 47.25 | 4.64 | 51.89 | 2.788 | 3.794 | 73.1 |
| **L4 (`T=2`)** | **1,710** | **61.91** | **4.64** | **66.55** | **2.722** | **3.726** | **56.0** |

- Target ms/round by verify width confirms the +30% visit ratio maps directly to compute cost: at width 4 target takes **41.24 / 41.94 / 43.05 / 56.27 ms** for L1/L2/L3/L4 (`+30.7%` for L4 vs L3); at width 6 it takes **49.71 / 50.46 / 52.33 / 67.60 ms** (`+29.1%` for L4 vs L3).
- The DSpark draft network is the **shared stock `mtp` draft model** (non-LoRA; its pass time is **4.64 ms/round on all four profiles** to two decimals). It proposes only **~3.8–4.0 draft tokens per round** regardless of target depth. L4 accepts a slightly *lower* fraction of those proposals (**68.39%** weighted acceptance vs **71.55%** on L3, and 70.25% on L1), so L4 nets **2.722 accepted draft tokens per round vs L3's 2.788 (−2.4%)**.
- Combining those two numbers explains L4 completely: **`66.55 ms ÷ 3.726 tokens = 17.86 ms/token` vs L3's `51.89 ms ÷ 3.794 = 13.68 ms/token` (+30.6% slower per token, i.e. 56.0 vs 73.1 tok/s)**.
- Put another way: across 48 tasks L4 needs **235 fewer verify rounds than L3** (1,710 vs 1,945, −12.1%), yet it spends **105.86 s of target compute** vs L3's **91.90 s (+15.2% more target pass-seconds)**. Its token-length reduction (−13.7% vs L3) is simply smaller than its per-round compute increase (+28.3% target+draft ms/round: 66.55 vs 51.89 ms).
- Also note baseline L3 already pays a small **wide-LoRA per-round tax**: 47.25 ms vs L1's 44.51 ms (+6.2% per verify round) for 8-target LoRA projections (including 4-group `wo_a` GEMV pairs and separate shared-expert W1/W3/W2 path) — which DSpark on L3 offsets via −18% fewer thinking tokens.

**(3) Prefill is looped too (`lora_schedule` applies to prompt fill):**
- `model.zig:1292-1294` and `visitPrompt` (`model.zig:1199-1212`) apply the **52-visit recurrent schedule with `ws.save`/`ws.enter` during prompt prefill**, just as in target verification (as documented in the Dec 16 architecture report: same schedule for prompt and verify). That is why L4's mean prompt `prefill_s` is **0.393 s vs ~0.300–0.307 s** (+31%) and p50 TTFT is **382 ms vs 290 ms** (+32%). Even on prompts where generation is short, L4 starts behind.

![L4 verify round cost and acceptance mechanism](figures-2026-12-23/fig2_l4_mechanism.png)

![L4 target verify ms per round and prefill time](figures-2026-12-23/fig5_l4_round_and_prefill_cost.png)

### 4.4 When could recurrence ever help, and is there anything to fix in our code?

- **For serving Wall/s and J/s on this engine, T=2 loop on the target cannot win as currently coupled to DSpark.** Recurrence in the target is only economical if **the drafter can also run recurrently (or predict longer blocks per target pass)** so fewer target verify passes are needed — or if recurrence solves **meaningfully harder tasks** on harder panels (P2 GPQA / P3 multi-turn tool use) where L1/L3 fail. P1 is near ceiling (93.8% L1) and cannot measure a hard-task lift that needs ≥10–15 pp improvement to offset +31% per-round compute.
- **What about a code bug?** None found in the re-entry, cache, tap, scale or graph logic — and Dec 16's fork report independently verified **native vs DSpark token-ID equality on L4** (target math matches its own non-speculative forward). The checkpoint is also a **step-128 pilot** (`mixture88/DeepSeek-V4.1-Flash-1214-Loop`), not a converged production recipe.
- **Production recommendation stands and is strengthened:** disable L4 in routine serving (`TF_DS_ENABLE_LOOP_MAX=0`). Exact incremental device allocations for L4 that disappear when it is off (`model.zig:652-661`, `lora.zig`, `workspace.zig`): `core` + `coda` LoRA weights (~110 MB combined safetensors on disk), `loop_rings` KV windows = **6.75 MiB per rank** (`12 layers × 4 slots × (128+16) × 512 × 2 B` = 144 KiB/layer/slot — small), workspace `anchor`/`pair`/`mid` buffers (scales with `max_rows`), and a separate 52-layer HIP graph bank. Routine serving gets simpler graphs, no non-stock profile surface, and one fewer resident profile to maintain. Keep L4 available on the ablation branch (`-max` when `TF_DS_ENABLE_LOOP_MAX=1`) if Stage B P2/P3 hard-task quality is later tested explicitly for scientific completeness.

## 5. Artifacts and traceability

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

## 6. Production promotion record — 2026-12-23 03:15 CET

### 6.1 The ds41-loom error that occurred first (03:00:09 CET) — what happened and why

- **Unit that crashed:** production `dsv41-1214-loom-ab.service` running the **promoted M1 binaries** (`tensorfold-native` `2302399f…`, `tf-dsv41-lanes` `6effc76a…`), **not M2**. The M2 loopback test had finished ~25 min earlier and `$ROOT` binaries were verified M1 right before the crash window.
- **Trigger workload:** external LAN agent client **`192.168.88.247`** sending heavy concurrent long-context requests (`thinking=True`, `effort=low`, prompt sizes **~84K–112K tokens** each). Engine logs show multiple overlapping prefill cut-ins across all 4 slots (`prompt of 105,793 tokens cuts in; the pass in slot 2 waits`, `3 other stream(s) live`, `extent at 522,240` — near the 524,270 context limit, `restores state ...` evictions, RDMA collectives busy). GPU temps on both nodes were ~80 °C (`strix3` amdgpu 80 °C at 02:59:35).
- **Failure chain on strix4 (`amdgpu 0000:be:00.0`):**
  1. `03:00:09` `HW Exception by GPU node-1 ... reason :GPU Hang`; tensorfold server aborted (core dumped 03:00:28).
  2. `03:00:10` `SMU: No response msg_reg: f resp_reg: 0` and `Failed to export SMU metrics table!` — SMU power firmware stopped answering (previously only observed on strix3; **this is the first documented strix4 SMU wedge**).
  3. Rank 0 exit caused rank 1 on strix3 to time out cleanly (`prompt_engram layer 1` progress-deadline timeout after 30 s, `PeerLost` / `follow: Timeout`) and exit by 03:00:35 (strix3 stayed healthy, 0 SMU faults).
  4. Kernel attempted recovery: VPE queue reset failed, MES `REMOVE_QUEUE` failures every ~4–5 s, `Mode2 reset failed!` / `ASIC reset failed with error -62` at 03:01:40. Per `DS41-1214-Stall-Root-Causes-2026-12-20.md`, once Mode2 reset fails on an SMU wedge **only a host reset recovers**; driver reload does not clear wedged PMFW, and `pair.sh` preflight rightly refuses to load 105 GiB onto an SMU-faulted GPU.

### 6.2 Recovery and M2 promotion (user approved `reboot_now`, M2-only)

1. Staged `install_m2_files.sh` and `promote_m2_body.sh` on strix4 before reboot (staged `bin-m2` binaries were already verified on both nodes).
2. Clean root `systemctl reboot` of strix4 (`03:09`); user unlocked LUKS at console; strix4 returned on new `boot_id` `d2a5ab08-0703-4d1b-a5d1-7e46cb58007e` at `03:14:15` (~4.5 min total incl. reboot + LUKS unlock). Strix3 was **not** rebooted.
3. Pre-install health verified on new boot: `SMU: No response` count **0** on both strix4 and strix3, strix4 `amdgpu` `temp1_input` readable again at `33.0 °C`.
4. Installed **only** the two M2 binaries atomically into `$ROOT/host/zig-out/native-hip/bin/` on both nodes (`pair.sh`, `adapters.sh`, `serve-1214.conf` and Zig sources untouched — M2 vs M1 has **zero** Zig source diff, only embedded WMMA `decode.hsaco`). Updated the two binary lines in `B.sha256` and ran `sha256sum -c B.sha256` on both nodes. `TF_DS_ENABLE_LOOP_MAX` was **left unchanged** (still `1`).
5. Pre-M2 (M1) rollback copies saved before overwrite on both nodes in `~/loom/rollback-pre-m2-20261223/` (`tensorfold-native` `2302399f…`, `tf-dsv41-lanes` `6effc76a…`, plus `B.sha256`).

### 6.3 Post-promotion verification (all PASS, verified live at 03:16+ CET)

- `dsv41-1214-loom-ab.service`: **`active`**, `/health` `{"status":"ok","warming":false}`, all 4 model IDs (`live` connections 0 at check).
- Production binary files on strix4 **and** strix3: `tensorfold-native` `8449496b2db96f07ff680a882e69665b37f7410021e5ca0ea3fb6a28301b5078`, `tf-dsv41-lanes` `e9c53358980738092dd212fad89ed3be06230df29e92a38810c4389dd68d8545`.
- **Running process images** (`/proc/<pid>/exe` sha256sum) on **both nodes**: all running `tensorfold-nati`/`tf-dsv41-lanes` processes are the M2 binaries (rank 1 `/proc/37164/exe` = `e9c53358…`; rank 0 = `8449496b…`).
- Model profiles & LoRA schedule assertions all pass (`L1/none/40`, `L2/tiny-erc3/40`, `L3/...wide-t1/40`, `L4/...t2/52`; all four answered `'96'` to `12*8`).
- **L1 greedy token-hash parity on production `:18091`: 33/33 PASS on first attempt** (`verdict: PASS`).
- `SMU: No response` since start on both ranks: **0**.
- Promotion logs on strix4: `~/loom/sched-20261220/m1/m2-promote-20261223T021423Z/` (`PROMOTED_M2_OK` present). Scripts also in `tools-m1/install_m2_files.sh` and `tools-m1/promote_m2_body.sh` on the repo branch.

### 6.4 Rollback to M1 (if ever needed)

Pre-M2 M1 binaries and original `B.sha256` are on each node at `~/loom/rollback-pre-m2-20261223/`. Rollback is: stop `dsv41-1214-loom-ab.service` on strix4, wait both nodes' engine PIDs exit, `cp`+`mv` the two backup binaries atomically over `$ROOT/host/zig-out/native-hip/bin/` on both nodes (plus restore `B.sha256`), and start `dsv41-1214-loom-ab.service`. Automatic rollback in `promote_m2_body.sh` implements this exact sequence and was armed throughout promotion.

### 6.5 Operational note on the strix4 SMU wedge

This was the first SMU wedge logged on strix4 (prior root-cause study had 7 wedges all on strix3 and explicitly noted strix4 had none). Both boxes run the same PMFW 100.9.0 (`MS-S1 MAX` BIOS), and `stall-fix.sh` fabric-clock floor was documented there as a partial non-reboot mitigation that is **not persistent across reboots** (strix4 just rebooted, so no clock floor is active). If SMU wedges recur under external long-context multi-prefill cut-in load on either node, consider re-testing the fabric-clock hold / BIOS PMFW mitigation or capping concurrent external prefill cut-ins — not applied here since only M2 promotion was requested.
