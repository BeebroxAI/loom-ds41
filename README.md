# Loom DS41 1214 · comparison fork

| Arm | API on Strix4 | Model ID | Engine |
|---|---|---|---|
| A · frozen control | `http://192.168.88.240:18089/v1` | `dsv41-1214-loom` | `1214-no-adapters-engine-20261216` |
| B · independent fork | `http://192.168.88.240:18091/v1` | `dsv41-1214-loom-ab` | `agent/loom-dsv41-1214-18091` |

Both start with the same adapter-free engine and verified read-only model inputs. Each uses its own binaries, service and TP port. **Only one arm fits on Strix4 + Strix3 at once.** The inactive port is offline, not forwarded. Neither arm changes the Strix1/2 deployment.

On Strix4, with dashboard jobs and other clients paused, use `~/loom/deepseek-v4.1-flash-1214-18091/switch.sh 18091` for B or `~/loom/deepseek-v4.1-flash-1214-18091/switch.sh 18089` to restore A. The switch checks for idle requests, waits for both GPU locks between services, then waits for readiness. Allow for a full model reload. Startup failure triggers an attempt to restore the previous arm.

Compare with identical messages, tools, seed, sampling, draft policy and concurrency, changing only the URL and model. Exclude startup and one warm-up per shape. Keep cold and repeated prefills separate. For task trials use independent copies of the same starting state and verify the outcome; for throughput record TTFT, prompt tokens/s and generated tokens/s separately. Repeat with reversed ordering to expose storage or temperature bias.

Run `python3 kit-1214/trial.py 18089 --tokens 256 < task.txt > a.json` from the comparison checkout. After switching and warming B, repeat with `18091` and `b.json`. Add `--native` to both commands to disable drafting. Check `task_sha256` for identical inputs/settings and `token_sha256` for greedy parity. The JSON includes the answer (keep sensitive results local), finish reason, TTFT, uncached prompt throughput from server prefill time and client decode throughput from the first content event to `[DONE]`. A one-token reply has no decode rate; short replies and `length`-limited answers are not task success measurements.

**Optimized baseline without loop adapters:** use the kit tagged `1214-no-adapters-20261216` with engine branch `agent/loom-dsv41-1214-2026-12-16-no-adapters` (tag `1214-no-adapters-engine-20261216`). Large buffered gathers of at least 4,096 lookups use up to 128 readers including the caller. Smaller gathers, AIO and native decode admission retain their existing policy.

The [128-reader comparison](docs/DS41_1214/readers-20261216T164940Z/results.json) records the source and executable SHA-256s under `versions.candidate_delta`. Arm B measured 40.57/40.27 tok/s native short coding/prose, 98.79/53.83 with DSpark and 1,770/2,018 tok/s for first/repeat 32K prefill. The first 32K run beat both controls; scale residency and SSD latency varied. This is not a general concurrency gain or a 512K performance measurement.

The [buffered Engram results](docs/DS41_1214/buffered-20261216T125555Z/results.json) include the deployed hashes, native and speculative comparisons, and token parity. The [NVMe comparison](docs/DS41_1214/nvme-fleet-20261216T140511Z/results.json) records the remaining intermittent cold-read stalls. A repeated prompt can reuse weight rows even with zero prefix-cache hits.

## Layout

| Path | What it is | Where it came from |
| --- | --- | --- |
| `kit/` | TP2 pair workspace: `Makefile`, `pair.sh`, HIP kernels, index and compare tests, `runtime/hip_launch.hpp` | `~/loom/deepseek-v4.1-flash/`, the files outside `host/` |
| `kit-1214/` | 1214 kernels, build and test targets, launcher, rank configuration and Strix4 user unit | `~/loom/deepseek-v4.1-flash-1214/` on Strix4; shared sources matched Strix3 |
| `loom-rdma/1.0.0/` | Pinned transport source, license and checksums | Identical on both 1214 ranks |
| `docs/DS41_1214/` | Migration, readiness, timing and recovery reports; measured results include rejected trials | `~/AI-Takeover_NC/strix1/DS41/DS41_1214/` |
| `docs/posts/` | BeebroxAI announcement drafts for the **1214** EXL3 v3 `2.9 bpw` checkpoint (Hugging Face post, GitHub README) — written ahead of the migration, not a live-service claim | written 2026-12-14, figures quoted from [Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) |
| `docs/strix-halo-post.md` | The Strix Halo counterpart of the Mia-AiLab DGX Spark recipe: summary, measured performance, hardware and software requirements, Mellanox RoCE quick start, main settings, credits | written 2026-12-15 from run `live-ab-1797249316` |
| branch `agent/loom-dsv41-1017-2026-12-14` | The engine: StrixFold history plus one snapshot commit of the uncommitted Loom DS41-1017 optimisation work | `~/loom/deepseek-v4.1-flash/host/`, based on `0145d7f` |
| branch `agent/loom-dsv41-1214-2026-12-16` | 1214 engine snapshot on top of the 1017 snapshot | `host/` on Strix3 and Strix4 |

## Branches

`main` holds both kits, transport, docs and recipe. Each kit expects its matching engine branch at `host/` within the deployed kit.

Install A from the **kit tag** `1214-no-adapters-20261216`, not from this branch. For B, copy this branch's `kit-1214/` to `~/loom/deepseek-v4.1-flash-1214-18091/` on both hosts and check out the comparison engine as `host/` inside it. Build the two rank binaries and sync identical copies. On Strix4 link the fork's `dsv41-1214-loom-ab.service` into `~/.config/systemd/user/` and run `systemctl --user daemon-reload`. Both arms require the same `~/loom/loom-rdma/1.0.0/`, separately verified 1214 bundle, per-rank caches, Engram shards, vision tower and HIP deployment.

`agent/loom-dsv41-1017-2026-12-14` carries the StrixFold lineage (`Shoestring-dev/Strixfold`, base `0145d7f`) with a single commit on top: the working tree as it stood on 2026-12-14 — 22 modified files, 2 deleted (`rdma_core.zig`, `rdma_nic.zig`), 3 new (`zig/build/loom_rdma.zig`, `zig/src/families/dsv41/loom.zig`, `loom_head.zig`). Diff it against `0145d7f` to review the delta. The tree it was taken from is still being edited; this is a snapshot, not a handover.

## Not in this repository

Model weights, rank caches, build output and live credentials are not included.

## Re-sync

The commands below are for the 1017 kit and historical documents, not the 1214 engine. Preserve dated snapshots; use a new branch for a later engine revision.

```bash
L=~/loom/deepseek-v4.1-flash; D=~/AI-Takeover_NC/strix1/DS41/loom; W=~/loom/loom-ds41
rsync -a --delete --exclude __pycache__ "$L"/{Makefile,pair.sh,kernels,tests,runtime} "$W/kit/"
rsync -a --delete --exclude .git ~/tfp/qual/recipe/ "$W/recipe/" && rm -f "$W/recipe/.gitignore"
cp "$D"/DS41-EXL3-StrixFold-vs-Loom-TP2.md "$W/docs/"; cp "$D"/{hf-post,github-announcement}.md "$W/docs/posts/"
cp "$D"/../DS41_1214/DS41-1214-*.md "$W/docs/DS41_1214/"
cp "$D"/strix-halo-post.md "$W/docs/"
```

## Credits

- Models: [DeepSeek AI](https://huggingface.co/deepseek-ai) — `DeepSeek-V4.1-Flash-1017` and `DeepSeek-V4.1-Flash-1214`, MIT.
- EXL3 checkpoint and quality evaluation: [Mia-AiLab](https://huggingface.co/Mia-AiLab).
- EXL3 format and engine: [turboderp](https://github.com/turboderp-org), [ExLlamaV3](https://github.com/turboderp-org/exllamav3).
- Engine lineage: [StrixFold](https://github.com/Shoestring-dev/Strixfold) / [TensorFold](https://github.com/ashhart/TensorFold).
- DGX Spark recipe: [Tech2wild](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-vLLM-DGX-Spark), MIT.
- Beebrox · ISO 13485:2016 certified (SIQ M-194) · <info@beebrox.com>
