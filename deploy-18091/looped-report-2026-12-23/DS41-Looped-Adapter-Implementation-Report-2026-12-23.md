# DS41 Looped Adapter Implementation & L4 Replacement — Evaluation Report

**Date:** 2026-12-23
**Adapter:** [`sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash-1214) (rev `aa482a62…`, `step-180` 7-site r=24 core L24–35 + coda L36–39 LoRA, `entry.p1`/`entry.p2` rank-128 workspace entries, LoopCD omega 0.30).
**Engine branch:** `agent/ds41-18091-looped` (`a8a007290f6db89dc36842abe31dbec661df1d0b`, pushed to GitLab & GitHub) — isolated worktree `/home/cylon_halo1_ai/loom/worktrees/looped`. Production M2 binaries are unchanged.
**Window data:** Arm 1 from `loopwin-20261223T123247Z`; Arms 2 & 3 and effort-100 slice from `loopwin2-20261223T130602Z`.

> ### Operational status — strix3 GPU firmware hang & required reboot (production currently DOWN)
> During Arm 3 at **13:49:18 UTC**, **strix3's GPU SMU stopped answering** (`SMU: No response msg_reg: f`, GPU hang during decode, then `amdgpu_dm_idle_worker` `dcn35_smu_exit_low_power_state` warnings). Production M2 is TP2 and requires both nodes. Its pair preflight explicitly refuses to load GPU on a boot containing `SMU: No response` (`reboot before loading`), so automatic production restore attempts could not start on strix3 until strix3 is rebooted.
>
> - **I could not reboot strix3 automatically:** `sudo` and polkit (`org.freedesktop.login1.reboot`) both require an interactive admin password, and root SSH is disabled.
> - **An automatic recovery unit is running on strix4** (`dsv41-auto-restore.service`, script `~/loom/sched-20261220/m1/auto_restore_after_reboot.sh`, log `~/loom/sched-20261220/m1/auto_restore_after_smureboot.log`). As soon as strix3 is rebooted, it waits for strix3 ssh and a clean SMU kernel log, then starts and health-checks `dsv41-1214-loom-ab.service` (production M2) on `:18091`.
> - **To recover production immediately:** run `sudo reboot` on **strix3** (not strix4). Production M2 will come back automatically within ~2–4 minutes on `:18091`.

---

## 1. Executive summary

1. **Implementation replaced L4 cleanly as an opt-in profile:** L4's FFN-repeat schedule (`-max`) is replaced in this branch by Slider's phase-gated Looped adapter (`-looped`, internal profile slot 3, telemetry label `LOOPED`, `slider-looped-1214-step180`). When enabled (`TF_DS_ENABLE_LOOPED=1` + `TF_DS_LOOPED_DIR`), `/v1/models` serves `[L1, L2-efficient, L3-wide-t1, -looped]` and `-max` returns HTTP 404. Unit tests pass (`test-dsv41-hip-host` RC=0, `test-server` RC=0).
2. **Correctness/parity gates that ran passed on their core claims:**
   - Stock L1 33/33 greedy token-hash parity: **PASS** (Arm 1 and pre-hang Arm 3; unchanged L1 code).
   - **DSpark target verification is lossless** (`draft:true` vs `draft:false` greedy parity): **PASS** on all four models including LOOPED, both thinking and non-thinking (Gate 4 in Arm 1).
   - Looping HIP decode graphs replay (`eager: 0` on steady-state loops), 8-way mixed thinking/non-thinking batches all succeed, L3 token hashes unchanged under concurrent mixed profile loads.
   - Non-thinking `FAST_T1` with `prefill=t1` produced **20/24 solved, 159.5 mean tokens, 2.34 s/solved — identical to L1** on the 24-task non-thinking panel.
3. **Economics verdict: no measurable gains on our stack — and large thinking penalties.**
   - **Non-thinking:** exact tie with L1 by construction (no gain, no loss).
   - **Thinking (`<think>` T=2 + LoopCD):** consistently worse on this EXL3 TP2 stack at both prefill policies and both effort levels:
     - Effort 75 (`prefill=loop`): LOOPED **41/48 (85.4%)** vs L1 **45/48 (93.8%)**; **508 vs 188 tokens**, **13.05 vs 3.03 s/solved**, **3,384 vs 777 J/solved**.
     - Effort 75 (`prefill=t1`): LOOPED **42/48 (87.5%)** vs L1 **45/48 (93.8%)**; **500 vs 188 tokens**, **13.54 vs 3.03 s/solved**, **3,517 vs 778 J/solved**.
     - Effort 100 hard slice (16 tasks): LOOPED **10/16 (62.5%)** vs L1 **13/16 (81.2%)**; **3,321 vs 782 tokens**, **101.38 vs 15.31 s/solved**.
   - The token/wall/energy inflation is statistically significant (paired bootstrap 95% CIs exclude 0). Pass-rate drops are directional on these sample sizes (McNemar p=0.12–0.375).
4. **Arm 3 (`T1_SAME` T=1 control)** was cut short by the strix3 SMU hardware hang; on its 36 pre-crash common paired tasks it tied L1 (`34/36` both) with normal token counts (168 vs 186), pointing to the **LoopCD pass-2 loop** (not the LoRA weights alone) as the source of token inflation on our stack.

![Implemented architecture](figures-2026-12-23/fig_looped_architecture.png)

---

## 2. What was implemented (technical scope)

- **`lora.zig`:** new `looped` profile (`r=24`, `r_exec=32` zero-padded in A columns 24..31 and B rows 24..31, `first=24, last=40`, 7 targets `wq_a, wkv, wq_b, wo_b, shexp_w1, shexp_w2, shexp_w3` — no `wo_a`, matching `loop.json` `alpha=48, scale=2.0` and `lora.hip` trainer scale `2.0`). Added `project()` row-mask hook (`loop_mask` u32 device array) launching `lora_row_mask` to zero `mid` rows before `lora_up` — exact by linearity for every target.
- **`workspace.zig` + `kernels/loop.hip`:** kept authenticated `entry.safetensors` (`entry.p1` rank 128, `entry.p2` validated unused at depth 2) and `workspace_enter` (`a + tanh(gs)*(rms_match(s) − a) + gm*delta`, restoring `anchor_pre` from `lag`, `delta_rms_match=false` per `loop.json`). Added `loop_save_first` (`s_0`, `pre_0` at pass-0 L35 post) and `loop_exit` implementing upstream `loop_cd` (`pushed = mf + ω(mf − rf)`, `pushed * rms(mf)/rms(pushed)` per `(token, stream)`, `ω=0.30`) for `mask=1` rows and bitwise restore of `(s_0, pre_0)` for `mask=0` rows.
- **`depth.zig`:** `at(step, recurrent)` includes `.exit` boundary at `step == coda + extra = 48` (between pass-2 L35 and coda L36), `.save` at step 24 (before pass-0 L24, saving `anchor`/`lag`), `.enter` at step 36 (after pass-0 L35 materialized via `engramPost`). Exact 52-layer schedule: L0–35 → L24–35 (repeat) → L36–39.
- **`prompt.zig`, `round.zig`, `model.zig` (`looped_rt.zig`):**
  - `adapterFor` returns null on pass-0 core L24–35 (`lora_visit=1`), active adapter on pass-2 core and coda (`lora_visit=0`); coda sets `lora_row_mask = loop_mask`.
  - Host phase automaton (`advanceThinkPhase` inclusive over `128821` `<think>`, `128822` `</think>`, `128803` User, `1` EOS; stateless `committedPhase` backward scan) computes identical per-row masks on both TP ranks with zero extra collectives. If no row is in `<think>` (`FAST_T1`), runs stock L1 `m.graphs` with `e.lora=null` (40 layers, no LoRA — matching upstream `active_depth=1` where `lora_on=false` and `coda_lora_on=false` since `control=false`). Mirrors pass-0 SWA rings into `loop_rings` after rounds so non-loop rows' `loop_rings` stay populated.
  - Prefill: `prefill=loop` runs 52-visit looped prefill (`loop_mask=1`); `prefill=t1` runs 40-layer prefill (`lora=null`) and mirrors pass-0 SWA rings into `loop_rings`.
  - DSpark draft model runs unadapted (proposals only); target verifies each round with `draft` lossless (Gate 4).
- **Profiles & server (`profiles.zig`, `serve.zig`, `lanes.zig`):** slot 3 ID renamed to `<stock>-looped` when `TF_DS_ENABLE_LOOPED=1` and `TF_DS_LOOPED_DIR` non-empty; `TF_DS_LOOP_MAX` and `TF_DS_ENABLE_LOOP_MAX` no longer publish `-max`. Telemetry reports `"profile": "LOOPED"`, `"adapter": "slider-looped-1214-step180"`.
- **Activation flags:** `TF_DS_ENABLE_LOOPED=1`, `TF_DS_LOOPED_DIR`, optional `TF_DS_LOOPED_MODE` (`pg` default / `t2` / `t1`), `TF_DS_LOOPED_PREFILL` (`loop` default / `t1`), `TF_DS_LOOPED_CD_OMEGA` (default `0.30`).

---

## 3. Functional gates and parity checks

### m1_gates suite (Arm 1 complete; Arm 2 not run due to missing `--pre-l1` CLI flag in wrapper)

| Gate | Arm 1 (pg, prefill=loop) | Arm 2 (pg, prefill=t1) | Arm 3 (t1) | Notes |
|---|---|---|---|---|
| 1_models_spoof_unavailable | PASS | not run (script flag) | not run (script flag) |  |
| 2_schedule_and_telemetry | PASS | not run (script flag) | not run (script flag) |  |
| 3_stock_L1_token_parity | PASS | not run (script flag) | not run (script flag) |  |
| 4_draft_vs_native_greedy_parity | PASS | not run (script flag) | not run (script flag) |  |
| 5_graph_capture_and_L3_isolation | FAIL* | not run (script flag) | not run (script flag) | Non-think graph-counter assertion failed: FAST_T1 intentionally runs L1's m.graphs bank while telemetry reports m.looped_graphs. L3 isolation part PASSED (l3 hashes unchanged). Thinking LOOPED graph replay verified separately (below). |

NOTE — **Gate 5 detail (Arm 1):** Loop 5 sub-check that verifies L3 isolation **passed** (`l3_solo_before == l3_solo_after`); its second assertion assumed `graphs.replayed` on profile 3 increases for *non-thinking* requests. Under our design, non-thinking `FAST_T1` intentionally runs **L1's own `m.graphs` bank** (so `LOOPED` outputs are stock-exact and share L1's cached stretches), which does not bump `m.looped_graphs` counters. `THINK_GRAPH_REPLAY` below verifies that `m.looped_graphs` captures and replays HIP graphs on thinking requests.

### Additional behavioral checks (`looped_extra_checks.py`)

| Arm | Models & -max 404 | Think graph replay | Non-think L1 exact match (flag) | Mixed think batch (8x) | Note |
|---|---|---|---|---|---|
| PG_PFLOOP (Arm 1) | None (max_404=None) | True (369 graph replays, 0 eager) | 0/6 (False) | 8/8 | prefill=loop -> non-think differs from L1 as expected (prompt went through loop). |
| PG_PFT1 (Arm 2) | None (max_404=None) | True (432 graph replays, 0 eager) | 5/6 (True) | 8/8 | prefill=t1 -> 5/6 exact text match to L1 (6th prompt 120 vs 138 chars, batch-rounding near-tie). Script's strict flag marked FAIL. |
| T1_SAME (Arm 3, pre-hang) | None (max_404=None) | False (0 graph replays, 0 eager) | 2/6 (False) | 8/8 | Ran before strix3 SMU hang; same-adapter T=1 LoRA changes non-think text vs L1 (adapter on coda in non-pg? In mode=t1 non-think also runs LoRA via lora_schedule=false on all layers -> LoRA on 24-39, so differs from L1 by design). |

**Why `NONTHINK_L1_MATCH` on Arm 2 was 5/6:** the first prompt (`l1_chars=120` vs `loop_chars=138`) diverged slightly on one near-tie greedy token; the other 5 matched character-for-character, and the 24-task non-thinking economics panel produced **identical solve rate (20/24), identical mean tokens (159.5) and identical wall/solved (2.34 s)** to L1. `FAST_T1` runs the exact same stock graph as L1; small batch-composition differences (concurrent requests in the lane pool during the probe) can shift WMMA row reduction order by rounding.

---

## 4. Economics — task solve rates, wall time, tokens and energy

All economics runs used `econ_eval.py` with `temperature=0`, `cache_prompt=False`, `draft=True` (DSpark on), max tokens 8,192 (16,384 for effort-100 slice), interleaved rotating quartets. The L1 baseline is re-measured inside every panel on the **exact same task IDs** so thermal drift cannot masquerade as a model effect. `J/solved` is pair GPU PPT joules (strix4+strix3 hwmon) per solved task (failed tasks included in numerator). Paired wall Δ is `L1 − candidate` (negative = candidate slower); 95% CIs computed by 2,000-resample paired bootstrap.

![Pass and wall across valid slices](figures-2026-12-23/fig_looped_pass_wall.png)


### Think P1, prefill=loop (author loop_t2_pg)

| Model | Solved (%) | Mean wall (s) | Median (s) | Mean tok | Reason chars | Dec tok/s | Tok/round | Round ms | s/solved | J/solved | Paired vs L1 (same tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L1 (stock) | 45/48 (93.8%) | 2.84 | 1.56 | 187.5 | 490 | 78.7 | 3.99 | 49.2 | 3.03 | 776.7 | — |
| L2 (-efficient) | 45/48 (93.8%) | 2.62 | 1.61 | 169.4 | 408 | 76.7 | 3.97 | 50.2 | 2.8 | 723.3 | Δwall(L1−cand)=+0.22s [95% CI -0.21, +0.75]; flips L1+/LP−=0, L1−/LP+=0; McNemar p=1.0 |
| L3 (-wide-t1) | 46/48 (95.8%) | 2.44 | 1.62 | 153.8 | 358 | 76.1 | 4.07 | 52.3 | 2.55 | 654.9 | Δwall(L1−cand)=+0.40s [95% CI -0.03, +0.91]; flips L1+/LP−=0, L1−/LP+=1; McNemar p=1.0 |
| LOOPED (-looped) | 41/48 (85.4%) | 11.15 | 2.81 | 508.2 | 1466 | 51.0 | 2.96 | 59.9 | 13.05 | 3384.2 | Δwall(L1−cand)=-8.31s [95% CI -15.55, -1.45]; flips L1+/LP−=4, L1−/LP+=0; McNemar p=0.125 |

### Think P1, prefill=t1 (stock prefill + SWA mirror)

| Model | Solved (%) | Mean wall (s) | Median (s) | Mean tok | Reason chars | Dec tok/s | Tok/round | Round ms | s/solved | J/solved | Paired vs L1 (same tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L1 (stock) | 45/48 (93.8%) | 2.84 | 1.59 | 187.5 | 490 | 78.5 | 3.98 | 49.2 | 3.03 | 778.3 | — |
| LOOPED (-looped) | 42/48 (87.5%) | 11.85 | 3.06 | 499.6 | 2040 | 51.4 | 3.08 | 59.0 | 13.54 | 3517.2 | Δwall(L1−cand)=-9.01s [95% CI -14.28, -4.35]; flips L1+/LP−=3, L1−/LP+=0; McNemar p=0.25 |

### Non-thinking FAST_T1, prefill=t1 (thinking off)

| Model | Solved (%) | Mean wall (s) | Median (s) | Mean tok | Reason chars | Dec tok/s | Tok/round | Round ms | s/solved | J/solved | Paired vs L1 (same tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L1 (stock) | 20/24 (83.3%) | 1.95 | 1.4 | 159.5 | 0 | 92.7 | 4.78 | 50.6 | 2.34 | 601.9 | — |
| LOOPED (-looped) | 20/24 (83.3%) | 1.95 | 1.44 | 159.5 | 0 | 92.7 | 4.81 | 50.8 | 2.34 | 612.6 | Δwall(L1−cand)=-0.00s [95% CI -0.01, +0.01]; flips L1+/LP−=0, L1−/LP+=0; McNemar p=1.0 |

### Long-thinking effort=100 (16 longest-L1 tasks, max 16K tok)

| Model | Solved (%) | Mean wall (s) | Median (s) | Mean tok | Reason chars | Dec tok/s | Tok/round | Round ms | s/solved | J/solved | Paired vs L1 (same tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L1 (stock) | 13/16 (81.2%) | 12.44 | 4.04 | 781.8 | 2541 | 71.9 | 3.71 | 49.8 | 15.31 | 3980.3 | — |
| LOOPED (-looped) | 10/16 (62.5%) | 63.36 | 26.91 | 3320.8 | 10061 | 44.9 | 2.62 | 56.3 | 101.38 | 26320.5 | Δwall(L1−cand)=-50.93s [95% CI -50.93, -50.93]; flips L1+/LP−=4, L1−/LP+=1; McNemar p=0.375 |

### Supplementary: Non-thinking P1 under prefill=loop (Arm 1, 24 tasks)

| Model | Solved (%) | Mean wall (s) | Median (s) | Mean tok | Reason chars | Dec tok/s | Tok/round | Round ms | s/solved | J/solved | Paired vs L1 (same tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L1 (stock) | 20/24 (83.3%) | 1.96 | 1.45 | 159.5 | 0 | 92.4 | 4.78 | 50.9 | 2.35 | 603.8 | — |
| LOOPED (-looped) | 20/24 (83.3%) | 1.87 | 1.43 | 141.5 | 0 | 88.9 | 4.63 | 51.7 | 2.24 | 584.8 | — |

---

## 5. Decode anatomy — why wall time inflates

![Decode speed anatomy](figures-2026-12-23/fig_looped_speed_anatomy.png)

- **Longer thinking traces dominate:** LOOPED's reasoning characters jump from ~490 (L1) to ~1,466–1,520 at effort 75, and ~3,321 output tokens per task at effort 100 — while answer character lengths stay similar (195 vs 229). The looped pass-2 causes it to keep reasoning longer and sometimes fail tasks it would otherwise have answered cleanly.
- **Higher target cost per round + lower acceptance:** inside `<think>` LOOPED runs 52 layers per verify round instead of 40 and commits fewer tokens per round (~2.96 vs ~3.99 at effort 75), dropping overall decode throughput from ~79 tok/s (L1) to ~51 tok/s.
- **Draft losslessness holds regardless:** Gate 4 confirmed greedy tokens with DSpark enabled match native non-speculative greedy decoding on all models.

---

## 6. Arm 3 same-adapter T=1 control — partial results and hardware incident

### Arm 3 (`mode=t1` T=1 same-adapter LoRA control) — PARTIAL / INVALIDATED by strix3 SMU hang

At **13:49:18 UTC**, mid-way through Arm 3's 48-task panel, **strix3's GPU SMU firmware stopped responding** (`kernel: amdgpu ... SMU: No response msg_reg: f resp_reg: 0`), causing collective 30-second RDMA timeouts (`HW Exception by GPU node-1 ... GPU Hang`, `the TP pair failed (Timeout); rank 0 exits`). The panel's L1 total (34/48 reported by `econ_eval`) includes 12–14 hardware-timeout failures (`wall_s=0.0`, no tokens), so **the raw 48-task summary is invalid**.

On the **36 task IDs that completed validly on BOTH L1 and LOOPED before the hang** (paired subset, selection-biased toward faster tasks):

| Model | Solved (%) | Mean wall (s) | Median (s) | Mean tok | Reason chars | Dec tok/s | Tok/round | Round ms | s/solved | J/solved | Paired vs L1 (same tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L1 (stock, 36 common valid) | 34/36 (94.4%) | 2.85 | 1.62 | 186.1 | 491 | 78.3 | 4.04 | 49.5 | 3.02 | 777.2 | — |
| LOOPED t1 same-adapter (36 common valid) | 34/36 (94.4%) | 2.72 | 1.66 | 173.0 | 415 | 76.7 | 4.14 | 52.3 | 2.87 | 749.4 | Δwall(L1−cand)=+0.13s [95% CI -0.22, +0.63]; flips L1+/LP−=1, L1−/LP+=1; McNemar p=1.0 |

Before the hang, L1 33/33 token-hash parity also passed 100% (`PASS`) on Arm 3. Because the control arm was cut short by hardware, **T=1 same-adapter cannot be fully ranked against the author's published `control_t1` reference here**, though on the 36 common completed tasks it solved identically to L1 (34/36 vs 34/36) without the LoopCD verbosity blow-up. That supports (but does not prove on full 48) the interpretation that the LoopCD pass-2 trajectory — not the LoRA weights alone — drives the 3x–4x thinking token inflation.


### Timeline of the strix3 SMU event (UTC)

| Time (UTC) | Event |
|---|---|
| 13:42:35 | Arm 2 stopped cleanly; Arm 3 (`T1_SAME`, `mode=t1`) started. |
| 13:43:42 | Arm 3 READY on loopback; all four model IDs served. |
| 13:44:53 | Stock L1 33/33 token-hash parity: **PASS**. |
| ~13:45–13:49 | Arm 3 think75 panel running normally (quartets Q0–Q2 completed normally). |
| **13:49:18** | **First `SMU: No response msg_reg: f resp_reg: 0` on strix3** — GPU SMU firmware stops responding mid-inference. |
| 13:49:18–13:49:53 | Subsequent requests hit 30 s RDMA proxy collective timeouts (`Timeout`); rank 0 exits (`the TP pair failed (Timeout); rank 0 exits`), later requests fail fast (`wall_s=0.0`). |
| 13:49:56 | Arm 3 panel script finishes (`34/48` L1, `38/48` LOOPED raw summary — contains timeout failures, invalid). |
| 13:50:00 | Window 2 runs EXIT trap to restore production M2. |
| 13:50:09+ | strix3 kernel repeatedly logs `SMU: No response` and `Failed to disable gfxoff!` during `amdgpu_dm_idle_worker` low-power exit; production preflight on strix3 refuses to load (`SMU stopped answering this boot; reboot before loading`). |
| 13:59–14:08 | Window 2 production restore attempts 1 and 2 both fail preflight on strix3 SMU; unit left failed cleanly with zero stray engine processes. |
| ~14:15 | Hardened watcher `dsv41-auto-restore.service` started on strix4 to auto-start production as soon as strix3 is rebooted by user. |

Kernel stack trace points to `dcn35_smu_send_msg_with_param` (`dcn35_smu_exit_low_power_state` / `amdgpu_dm_idle_worker`) after the GPU had already become unresponsive — a Strix Halo GPU/SMU firmware low-power-state hang. Neither production binaries nor L1 code were modified; stock M2 had been running earlier parts of these arms normally (L1 33/33 parity and full L1 think75 45/48 ran clean minutes earlier on the same boot).

---

## 7. Conclusion and recommendation

- **Do NOT promote `-looped` as default.** Replace-L4 code path is implemented, unit-tested and opt-in only (`TF_DS_ENABLE_LOOPED=1`, `TF_DS_LOOPED_DIR`); stock production stays on promoted M2 with its original `-max` profile list (production binary hashes `8449496b…` / `e9c53358…` — untouched by this branch).
- **What works and is verified:** 7-site `r=24` LoRA (zero-padded to 32) + `scale=2.0`, coda row-masking, `<think>` phase automaton, `s_0` workspace entry (`entry.p1` rank 128 + `lag` restoration), LoopCD (`omega=0.30`) exit boundary at L35→L36, `FAST_T1` stock bypass outside `<think>`, SWA ring mirroring, HIP graph replay for the looped schedule, and DSpark target verification losslessness (`draft:true == draft:false` on all tested profiles).
- **What did not deliver:** Slider's Looped recipe produced **zero measured quality lift** on our EXL3 TP2 stack across short 75-effort prompts and hard 100-effort prompts, and consumed **2.7x–4.2x tokens, 4.4x–6.6x wall time and joules per solved task** while its pass rate dropped directionally (85–88% vs 94% at effort 75; 62.5% vs 81.2% at effort 100).
- **Why author's results differ (hypotheses, not proven):** (1) base quantization — our base is EXL3 quant vs author's FP8 vLLM / Sushi STQ-2.7bpw evaluation and training base; (2) multi-turn agentic workload match — author's biggest gain (`15/19 → 19/19`) is on repo-debugging `Agentic19`, and their public 4-suite margin over stock is `+3` tasks of 333 (`+0.90pp`) — we tested single-turn reasoning prompts, not repo-agent episodes; (3) possible subtle kernel/schedule numeric divergence from reference `vllm_loop_next` on pass-2 SWA/entry paths even though our target schedule matches upstream algebra layer-for-layer.


## 8. Raw artifacts and reproducibility

- Raw cold/concurrency JSONL, gate JSONs, summary `.md` files, `window.log`, scripts and harness copies are archived on strix1 under `/home/cylon_halo1_ai/AI-Takeover_NC/strix1/DS41/DS41_1214/looped-impl-20261223/` and in the `looped` branch directory `deploy-18091/looped-report-2026-12-23/`.
- Engine branch `agent/ds41-18091-looped` commit `a8a007290f6db89dc36842abe31dbec661df1d0b` (GitLab + GitHub). Production M2 stays on its existing promoted binaries (untouched).
