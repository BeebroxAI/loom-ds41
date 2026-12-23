# M1 Implementation & Candidate Verification Results (2026-12-23)

Branch: `agent/ds41-18091-m1-tinyerc3-wide-t1`
Scope: TinyERC3 on L2 with runtime pin/path overrides, new L3 `wide-t1` profile (`dsv41-1214-loom-ab-wide-t1`), `lora_schedule` split, `verifyProfiles` profile-2 mixed-batch fix, `econ_eval.py`, candidate loopback harness and §7 functional gates.

## Binary identity (candidate `bin-abl`)

Built on strix1 (`ds41-loom`, 10/10 steps; kernels `decode.hsaco` and `ds41.hsaco` unchanged from baseline):

| Binary | Candidate SHA-256 | Pre-M1 baseline (still running production) |
|---|---|---|
| `tensorfold-native` | `2302399fc213247caecba05781452ca87f9592286e33a61ee32f589722a4ebfb` | `9a8ddc9a6508b68fda4279ce2bd1f0fee9035e7f93863f6315ad95e37a724d69` |
| `tf-dsv41-lanes` | `6effc76a5a6025e0b37a1bed35328ead8f76a7d2b8289f68b03ec8849a921337` | `e9dd581bf999b006ebe1b269322ba1491e5f2ebe6c37bad67fa5fe02f32501fa` |

External HIP kit `$KIT` pin and `serve-1214.conf` SHA were untouched. Production binaries and `$ROOT/pair.sh` on strix4 and strix3 were **not modified**.

## Offline verification (strix1, no GPUs)

- `zig fmt --check` on all 7 modified `.zig` files: PASS.
- `test-server`: `3/3 steps succeeded; 142/143 tests passed (1 skipped)` — includes `profiles.zig` (4-model list, L3 `.profile == 2`) and `stream_preflight_test.zig` (L3 HTTP submission, raw JSON `"profile":2` spoof stays L1, 404 when `loop_max` disabled).
- `test-dsv41-hip-host`: `80/80 steps succeeded`, all tests passed (283 family tests: 275+ pass, 8 skipped, 0 fail, 0 crash). Also fixed two pre-existing test-harness issues in `lanes.zig`: `passModel` fixture left `m.zt` (`?*zip_clock.Clock`) uninitialized stack garbage causing 6 crashes, and the `ChunkFrame` profile rejection test used `profile = 2` (now valid → updated to reject `4`, accept `2`).
- `econ_eval.py` offline unit tests (`tools-m1/test_econ_eval.py`): PASS on strix1 and strix4 (reasoning-first `ttft_ms` vs `answer_start_ms`, `finish == 'length'` fail rule, graders, McNemar exact test).

## Functional gates (plan §7) on candidate loopback `http://127.0.0.1:18143`

Run dir on strix4: `~/loom/sched-20261220/m1/verify-20261223T002915Z/` (archived on strix1 under `~/AI-Takeover_NC/strix1/DS41/DS41_1214/tiny3-abl-20261223T003000Z/`).

| Gate | Result | Evidence |
|---|---|---|
| 1. `/v1/models` 4 IDs, spoof refusal, unavailable model 404 | **PASS** | Exact order `[stock, -efficient, -wide-t1, -max]`; raw `"profile":2` with `model=stock` ran `profile="L1"`; `-deep` → HTTP 404 |
| 2. Schedule & telemetry per profile (thinking on & off) | **PASS** | `speculative.proposer` reports: L1 `none` 40 layers; L2 `tiny-erc3` 40; L3 `mixture88-1214-step128-wide-t1` 40; L4 `mixture88-1214-step128-t2` 52; `enable_thinking` matches requested mode |
| 3. Stock L1 token-hash parity bridge vs pre-upgrade live `:18091` | **PASS** | **33/33** token SHA-256s match (`mismatches: []`) — pre-upgrade capture had 33/33 runs agree and ran solo |
| 4. Draft (`draft:true`) vs native (`draft:false`) greedy parity | **PASS** | **0 mismatches** across all 4 profiles × {thinking off, `reasoning_effort=75`} × 4 prompts (`max_tokens=96`) |
| 5. Graph replay & L3 state isolation from mixed concurrent profiles | **PASS (re-scored offline from recorded telemetry)** | Graphs active on all 4 banks: `replayed_per_req = [39, 39, 39]` (`captured_per_req = [0,0,0]` because banks were already captured during warmup — our script's initial `sum(caps) > 0` check wrongly required a fresh capture in Gate 5). L3 solo hash before == after 24 mixed concurrent requests (`88709c98…` == `88709c98…`), all 24 concurrent requests 200 OK. Fixed script condition added and verified via `m1_gates.py --rescore` (`gates_result_rescored.json`); raw measured data unchanged. |

Additional concurrency validation (`mix_isolate.py`, 3 rounds of 4 concurrent requests per scenario, on fixed binary): **10/10 scenarios PASS**, including `mix_L1_L2_L4_draft`, pure L1/L2/L4/L3 ×4, `native_mix_L1_L2_L4`, `mix_L1_L3_draft`, `mix_L3_L4_draft`, `mix_L1_L3_native`, `mix_all4_draft`.

### Bug found & fixed by Gate 5 during M1 bring-up

- **Symptom (first candidate run):** L3 solo, L1/L2/L4 mixes and pure L3×4 all ran fine, but mixed DSpark concurrency containing both L3 (`profile=2`) and L1 (`profile=0`) crashed both ranks with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in `_embed_init` (`grid=[2560,5,1]`, `R=20` draft rows).
- **Root cause:** `lanes.zig` `verifyProfiles` split mixed-profile rounds over hardcoded `for ([_]u8{ 0, 1, 3 })` — **profile `2` was omitted**. In a mixed window L3's windows were skipped by `verify`, leaving `out[i].sampled` uninitialized. Core lanes then consumed garbage `u32` tokens and fed them as input token IDs into the next DSpark draft pass, where `_embed_init` dereferenced `embed[bad_token_id]` out of range on both ranks simultaneously. Baseline was unaffected only because baseline never emitted profile `2`.
- **Fix:** iterate `[_]u8{ 0, 1, 2, 3 }` and explicitly scatter results back to `out[indices[j]]`. Verified by rebuilding, re-running gates (0 crashes) and passing all 10 `mix_isolate` scenarios.

## Measured C1 speed on candidate loopback (quiet, median of 3 runs after warmup)

Decode tok/s is client-measured `(completion_tokens - 1) / (wall_s - prefill_seconds)`; `round_ms` is engine telemetry mean round ms (`rounds_by_rows`); `acc` = `accepted / drafted` (DSpark median).

| Mode | Metric | L1 stock | L2 TinyERC3 (r=32, L30–37) | L3 wide-t1 (wide LoRA, 40 visits) | L4 wide-t2 (wide LoRA + recurrence, 52 visits) |
|---|---|---:|---:|---:|---:|
| Native thinking off (cap 160) | decode tok/s | **40.06** | **39.06** | **36.83** | **28.48** |
| | round ms | 24.94 | 25.59 | **27.13** | 35.09 |
| DSpark thinking off (cap 192) | decode tok/s | **55.20** | **52.60** | **54.47** | **43.22** |
| | round ms / acc | 40.29 / 0.540 | 41.23 / 0.526 | **42.08 / 0.582** | 55.83 / 0.554 |
| DSpark thinking ON `effort=75` (cap 224) | decode tok/s | **59.06** | **59.72** | **56.08** | **49.49** |
| | round ms / acc | 40.77 / 0.583 | **41.95 / 0.601** | 43.83 / 0.610 | 57.01 / 0.651 |

Pre-change live `:18091` idle reference on the original binary (measured just before candidate windows): L1 native **40.03** tok/s (round 24.96 ms), L2 TinyERC1 pilot native **38.83** (25.74 ms), L4 native **28.19** (35.45 ms). Cross-start L1 drift between live production and candidate loopback is **+0.1%** (`40.03` vs `40.06`), confirming the bridge.

Key comparisons:
- **L3 wide-t1 vs L4 (recurrence ablation):** native decode **+29.4%** faster than L4 (`36.83` vs `28.48` tok/s), target round latency **−22.7%** (`27.13` vs `35.09` ms); DSpark thinking-off **+26.1%** faster; DSpark thinking-on **+13.3%** faster. L3 sits within ~8% of L1 native (`40.06`) — wide LoRA alone costs ~2.2 ms/round over stock, whereas adding recurrence costs another ~8 ms/round.
- **L2 TinyERC3 vs old L2 TinyERC1 pilot:** native `39.06` vs `38.83` tok/s (**+0.6%** — pilot bridge), DSpark thinking-on `59.72` vs live pilot's earlier `57.64` (cross-start; within-candidate L2-3 `59.72` vs L1 `59.06` is +1.1% on these 224-token samples).

## `econ_eval.py` live smoke (4 easy tasks, thinking ON effort=75, max_tokens=768, rotating quartets)

Per-task pair GPU joules measured via `economics_power.measure` on both nodes' amdgpu PPT (not AC wall power). **Smoke only (4 tasks) — not a promotion gate.**

| Model | Solved | Wall s / solved | GPU J / solved | Mean TTFT ms | Mean tokens |
|---|---:|---:|---:|---:|---:|
| L1 stock | 4/4 | 2.01 | 488.7 | 295.6 | 140.2 |
| L2 TinyERC3 | 4/4 | 1.97 | 501.2 | 300.3 | 137.2 |
| L3 wide-t1 | 4/4 | 1.95 | 500.3 | 301.1 | 132.8 |
| L4 wide-t2 | 3/4 (1 fail included in J) | 3.54 | 919.4 | 387.2 | 129.2 |

Mean idle pair GPU draw measured in same window = **33.26 W** (`j_per_solved_idle_sub` requires passing `--idle` retention in summary — minor evaluator polish before Stage A: currently `summarize_rows` looked up `summary.get('_idle_W')` which wasn't set; fix before full P1 so idle-sub J/solved computes).

## Production status after M1 candidate windows

Production was **fully restored** after every window by a `trap` (`restore-prod`): `:18091` serving with original binaries (`9a8ddc9a` / `e9dd581b`), original 3 model IDs, `warming=false`, and **0 `SMU: No response` kernel lines on both strix4 and strix3**.

Promotion of M1 to production and running the full P1 (48-task) / longer economics screens are **next-step options requiring a separate operator window** — promotion instructions and Tier-1 (adapter-pin) / Tier-2 (binary) rollback are in the improvement log in `~/AI-Takeover_NC/strix1/DS41/DS41-Engine-Band-Map-and-Improvements-2026-12-23.md`.

---

## Promotion to production `:18091` (executed 2026-12-23, user-approved)

- **Status:** M1 is **live in production** on `dsv41-1214-loom-ab.service` (`http://192.168.88.240:18091`) on both strix4 and strix3. Promotion performed by user instruction prior to running the multi-hour Stage A P1 economics screen (Stage A remains optional follow-up; Tier-1 pin rollback to TinyERC1 is ready if needed).
- **Installed files on both `$ROOT` (`~/loom/deepseek-v4.1-flash-1214-18091`)** (atomic `mv` while engines stopped):
  - `host/zig-out/native-hip/bin/tensorfold-native` SHA `2302399fc213247caecba05781452ca87f9592286e33a61ee32f589722a4ebfb`
  - `host/zig-out/native-hip/bin/tf-dsv41-lanes` SHA `6effc76a5a6025e0b37a1bed35328ead8f76a7d2b8289f68b03ec8849a921337`
  - `pair.sh` SHA `de70d6e8e7d0b74f15654659f77c56e3f93496731328fdd45bcb98a06790d3a3`
  - `serve-1214.conf` unchanged SHA `209fb271e54f1b7e6f2fb38f811feed08cf761f59f8cb21d02d5b109f5cf3d3b`
  - `adapters.sh`, `econ_eval.py` and the 7 modified `.zig` source files synced; `B.sha256` regenerated cleanly and verified with `sha256sum -c` on both nodes (pre-change `B.sha256` saved as `B.sha256.pre-m1` and in the rollback dir).
- **Downtime & bring-up:** engines stopped and verified gone in 3 s; file install + `B.sha256` verify took 4 s; production restarted once and reached `warming=false` after **88 s** total from stop. Full post-start checks completed at ~150 s; Strix3 SMU watch through 250 s from start clean.
- **Post-promotion verification on live `:18091`:**
  - `/v1/models`: `["dsv41-1214-loom-ab", "dsv41-1214-loom-ab-efficient", "dsv41-1214-loom-ab-wide-t1", "dsv41-1214-loom-ab-max"]` (all 4 profiles live; `TF_DS_ENABLE_TINYERC1=1` and `TF_DS_ENABLE_LOOP_MAX=1` preserved from `.profiles` and unit env).
  - L2 `-efficient` runs `adapter=tiny-erc3`, `profile="L2"`, 40 layers; L3 `-wide-t1` runs `adapter=mixture88-1214-step128-wide-t1`, 40 layers; L4 runs 52 layers. All 4 answered `'96'` to `12 * 8` (thinking on).
  - **L1 stock token-hash parity on live production vs pre-upgrade capture: 33/33 match (`verdict: PASS`).**
  - `0` `SMU: No response` lines on strix4 and strix3; systemd unit `active`.
- **First promotion attempt note (transparency):** an initial script run (`01:04:26`) stopped production but its installer failed before writing any files because of `ssh strix4` self-SSH host-key rejection and a `$HOME` path expanded locally before SSHing to strix3. Rollback also aborted on `ssh strix4`; production was immediately restarted manually on original `9a8ddc9a`/`pair.sh` (`3bf1c517`) and verified healthy (~102 s interruption, zero files modified). The rewritten script removed self-SSH, added pre-stop staging checks and verified per-rank `$HOME` paths; its dry safety test confirmed the installer refuses to touch running engines.
- **Rollback paths on both nodes:**
  - Full pre-M1 rollback files: `~/loom/rollback-pre-tinyerc3-20261223/` (`bin/tensorfold-native` `9a8ddc9a…`, `bin/tf-dsv41-lanes` `e9dd581b…`, original `pair.sh` `3bf1c517…`, `B.sha256.live`).
  - Tier-1 adapter-only rollback to old L2 pilot (keeps new binary and L3/L4): add systemd drop-in `~/.config/systemd/user/dsv41-1214-loom-ab.service.d/51-revert-l2.conf`:
    ```ini
    [Service]
    Environment=TF_DS_L2_DIR=loom/deepseek-v4.1-flash-1214-18091/adapters/tiny-erc1
    Environment=TF_DS_TINYERC_PIN=44c8253a6fef681b72994b029c0102c208524dc47ef2c04b71f7020b85ce8e47
    ```
    (`TF_DS_L2_DIR` relative paths resolve per-rank `$HOME` in `pair.sh`.) Then `systemctl --user daemon-reload` and one production restart (~90 s). Remove the drop-in to return to TinyERC3.
