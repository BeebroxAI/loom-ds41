# M1 Tools — TinyERC3 L2 + `wide-t1` L3 Ablation, Parity Gates and Joule Evaluator

## What M1 changes vs the 2026-12-20 deployed baseline (`91f7786a`)

- **L2 (`dsv41-1214-loom-ab-efficient`)** now loads **TinyERC3** (`JordiHugging/DeepSeek-V4.1-Flash-1214-TinyERC3`, `mlx_1pass` single-pass bundle at `43acfdccb245164c7ec072eb13be9502a997c3e8`, rank 32, alpha 64 → scale 2.0, layers 30–37, 5 targets). Default pin is `tiny3_digest` (`1fcc6b48…`). `adapters.sh` provisions `tiny-erc3` alongside `tiny-erc1` and `loop-1214` (all three untouched after download, SHA-verified).
  - Path override: `TF_DS_L2_DIR` (`l2_dir` in `pair.sh` — accepts absolute path or path relative to each rank's `$HOME` so rank 0 on strix4 and rank 1 on strix3 resolve their own homes).
  - Pin override: `TF_DS_TINYERC_PIN` (`tinyerc_pin` in `pair.sh` — 64 lowercase hex, validated by `parsePin` and `pair.sh`; default TinyERC3).
  - Model/adapter startup fingerprint uses the resident `Adapter.pin` so a different L2 adapter never reuses another adapter's identity string.
  - **Tier-1 rollback to TinyERC1 without recompiling:** set `TF_DS_L2_DIR=loom/deepseek-v4.1-flash-1214-18091/adapters/tiny-erc1` and `TF_DS_TINYERC_PIN=44c8253a6fef681b72994b029c0102c208524dc47ef2c04b71f7020b85ce8e47` (e.g. in a systemd drop-in `51-revert-l2.conf` for production or env for candidate).
- **New L3 (`dsv41-1214-loom-ab-wide-t1`, profile integer `2`)**: runs the `wide` (Mixture88, r=16, L24–37, 8 targets) LoRA **once per token** (40 layer visits, no workspace `.save`/`.enter`, no `loop_rings` repeat) for the causal recurrence ablation against L4 (`T=2`, 52 visits).
  - Implemented via `prompt.Engine.lora_schedule`: `bindLora(profile)` sets `lora = adapterFor(profile)` and `lora_schedule = (profile == 3)`. Schedule loops use `e.lora_schedule` in **three** places (`round.zig` `forward`, `model.zig` `fillWhole` and `fillSplit` — changing only `round.zig` would leave prefill recurring at 52 visits). LoRA math (`wo_a`, `shexp_w2`, `wo_b`, etc.) keeps using `adapter.recurrent()`, which is `adapter.workspace != null` and true for `wide`.
  - Own HIP graph bank `t1_wide_graphs` (`graphsFor(2)`) separate from `graphs` (L1), `efficient_graphs` (L2), `recurrent_graphs` (L4).
  - Published by `server/profiles.zig` whenever `TF_DS_LOOP_MAX` is set (`ids` deterministic order `[stock, efficient, wide_t1, max]` filtered by non-null adapters); `resolve` maps it to `.profile = 2` only via model ID (raw JSON `"profile":2` is ignored).
- **Mixed-profile verify fix (`lanes.zig` `verifyProfiles`)**: baseline had `for ([_]u8{ 0, 1, 3 })` — omitting profile `2` caused L3 windows in mixed-profile decode rounds to be skipped by `verify`, leaving `sampled`/`drafts` uninitialized and feeding garbage token IDs into DSpark `_embed_init` (HSA `MEMORY_APERTURE_VIOLATION`). Fixed to iterate profiles `0..3` with explicit result scatter back to `out[indices[j]]`. Also `readProfile` now accepts `0..3` and rejects `>3`, and telemetry labels are `none`, `tiny-erc3`, `mixture88-1214-step128-wide-t1`, `mixture88-1214-step128-t2`.
- **`pair.sh`**:
  - `TF_DS_BIN_DIR` (`bin_dir`, `$HOME`-relative or absolute) overrides binary directory so candidate runs never overwrite live `$ROOT/host/zig-out/native-hip/bin`.
  - When `TF_DS_INTERACTIVE=0` (loopback `127.0.0.1:18143`), `MAX_TOKENS` defaults to `TF_DS_MAX_TOKENS_CAP` (default `8192`, not `256`) so thinking-ON evaluations can run on loopback. `TF_DS_LONG` still defaults to `1` (`CONTEXT=524288`, `POOL=1048576`).

## Files

- `../econ_eval.py` (in `kit/`): thinking-ON/OFF wall and GPU-domain joule evaluator. `ttft_ms` timestamps first token of either `reasoning_content` or `content`; `answer_start_ms` tracks first `content` token; per-task C1 serial runs wrapped in `economics_power.measure` give pair joules across both nodes including failed tasks in J/solved and Wall/solved numerators; Latin-rotated quartets; `/proc/diskstats` read-latency deltas per task; deterministic math/python/json/mcq graders; paired bootstrap CIs and McNemar tests; C4 batch mode via `--concurrency 4`.
- `test_econ_eval.py`: offline unit tests (`python3 test_econ_eval.py`) with a fake SSE server verifying reasoning-first TTFT and length-cap failure.
- `make_p1_panel.py`: generates `panel_p1.json` (48 tasks: 16 math, 20 python, 12 json; sha `0294f925…`) and `panel_smoke.json` (8 tasks; sha `7b62c84b…`).
- `l1_parity_probes.py`: `capture` / `verify` of L1 greedy token hashes (`draft` true/false, thinking on/off, ~4K context).
- `m1_gates.py`: plan §7 functional gates (models/spoof/404, per-profile schedule telemetry via `speculative.proposer`, L1 parity bridge, draft-vs-native greedy parity on all 4 profiles, graph capture/replay and L3 solo isolation before/after mixed concurrent L1/L2/L4 windows).
- `speed_snapshot.py`: compact C1 native / DSpark / thinking speed and acceptance snapshot.
- `mix_isolate.py`: 10 concurrency mixes isolating profile-specific vs cross-profile concurrency faults.
- `cand-m1-run.sh`: `start` (stops prod, preflights candidate, starts `dsv41-cand-abl` on `127.0.0.1:18143`), `stop`, `restore-prod` (verifies both ranks gone, restarts production unit, checks hashes) and `status`.
- `verify_window.sh`: one-shot candidate verification window with a `trap` that always restores production `:18091`.
- `diag_window.sh`: baseline-vs-candidate binary A/B diagnostic window (used to prove the `verifyProfiles` profile-2 crash was specific to L3-in-mix and then fixed).

## Build and offline gates (on strix1 only)

```bash
# Offline CPU/host tests (no GPUs needed):
bash host/tools/dsv41-hip/zig_build.sh -Drocm=$HOME/opt/rocm-10.0 -Dhipcc=$HOME/opt/rocm-10.0/bin/hipcc test-server --summary all
bash host/tools/dsv41-hip/zig_build.sh -Drocm=$HOME/opt/rocm-10.0 -Dhipcc=$HOME/opt/rocm-10.0/bin/hipcc test-dsv41-hip-host --summary all
# Candidate executables (reuses prebuilt build/ds41.hsaco and build/decode.hsaco — kernels unchanged):
make ranks   # or bash host/tools/dsv41-hip/zig_build.sh -Drocm=... -Dhipcc=... ds41-loom --summary all
```
