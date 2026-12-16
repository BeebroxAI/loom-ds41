# loom-ds41 · Loom on DeepSeek-V4.1-Flash

The Loom workspace for DeepSeek-V4.1-Flash EXL3 on the Strix pair: the TP2 kit, the engine delta, the measurements, the BeebroxAI posts, and the DGX Spark recipe that came with the checkpoint.

**1214 snapshot, 2026-12-16:** Strix4 runs rank 0 (API and scheduler) and Strix3 runs rank 1 (worker). `dsv41-1214-loom.service` starts `pair.sh --serve-compact` on port `18089` with DSpark, native vision and four request slots sharing a 1M-token pool. Two 512K allocations fill the pool. The independent Strix1/2 **1017** kit and engine snapshot are unchanged.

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

For the optimized 1214 baseline, copy `kit-1214/` to `~/loom/deepseek-v4.1-flash-1214/` on each rank and check out `1214-no-adapters-engine-20261216` there as `host/`. The earlier engine branch `agent/loom-dsv41-1214-2026-12-16` remains the pre-128-reader control. Install `loom-rdma/1.0.0/` under `~/loom/loom-rdma/1.0.0/` and run `sha256sum -c SHA256SUMS` in that directory. The supplied configuration is specific to the Strix pair. It requires the separately verified 1214 bundle, per-rank caches, Engram shards, vision tower and HIP deployment.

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
