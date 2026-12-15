# loom-ds41 · Loom on DeepSeek-V4.1-Flash

The Loom workspace for DeepSeek-V4.1-Flash EXL3 on the Strix pair: the TP2 kit, the engine delta, the measurements, the BeebroxAI posts, and the DGX Spark recipe that came with the checkpoint.

**Live: the 1017 checkpoint on Strix1 + Strix2.** The 1214 migration is not done; it is being implemented on the new pair — **Strix4 as head (rank 0, API and scheduler), Strix3 as worker (rank 1, build and conversion)** — while Strix1/2 stay up as the independent reference.

Serving today: systemd user unit `ds41-loom.service` → `pair.sh --serve`, DeepSeek-V4.1-Flash-**1017** EXL3, tensor-parallel 2 across Strix2 (rank 0) and Strix1 (rank 1), DSpark on, 111 GiB memory cap. Reached through BeebroxAIDash.

## Layout

| Path | What it is | Where it came from |
| --- | --- | --- |
| `kit/` | TP2 pair workspace: `Makefile`, `pair.sh`, HIP kernels, index and compare tests, `runtime/hip_launch.hpp` | `~/loom/deepseek-v4.1-flash/`, the files outside `host/` |
| `docs/DS41_1214/` | The 1214 port: checkpoint migration plan (deltas, loader work, gates) and the Strix4-head deployment readiness assessment | `~/AI-Takeover_NC/strix1/DS41/DS41_1214/` |
| `docs/posts/` | BeebroxAI announcement drafts for the **1214** EXL3 v3 `2.9 bpw` checkpoint (Hugging Face post, GitHub README) — written ahead of the migration, not a live-service claim | written 2026-12-14, figures quoted from [Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) |
| `docs/strix-halo-post.md` | The Strix Halo counterpart of the Mia-AiLab DGX Spark recipe: summary, measured performance, hardware and software requirements, Mellanox RoCE quick start, main settings, credits | written 2026-12-15 from run `live-ab-1797249316` |
| branch `agent/loom-dsv41-1017-2026-12-14` | The engine: StrixFold history plus one snapshot commit of the uncommitted Loom DS41-1017 optimisation work | `~/loom/deepseek-v4.1-flash/host/`, based on `0145d7f` |

## Branches

`main` holds the workspace only: kit, docs, recipe. No engine source.

`agent/loom-dsv41-1017-2026-12-14` carries the StrixFold lineage (`Shoestring-dev/Strixfold`, base `0145d7f`) with a single commit on top: the working tree as it stood on 2026-12-14 — 22 modified files, 2 deleted (`rdma_core.zig`, `rdma_nic.zig`), 3 new (`zig/build/loom_rdma.zig`, `zig/src/families/dsv41/loom.zig`, `loom_head.zig`). Diff it against `0145d7f` to review the delta. The tree it was taken from is still being edited; this is a snapshot, not a handover.

## Not in this repository

Weights, rank caches, and build output. The engine working tree is 8.6 GB of that; only tracked source is here. The 1214 checkpoint and its Engram shards are being downloaded outside this repo, for the Strix3 + Strix4 build.

## Re-sync

The kit and docs are copies of a live workspace, so they drift. To refresh from the machines:

```bash
L=~/loom/deepseek-v4.1-flash; D=~/AI-Takeover_NC/strix1/DS41/loom; W=~/loom/loom-ds41
rsync -a --delete --exclude __pycache__ "$L"/{Makefile,pair.sh,kernels,tests,runtime} "$W/kit/"
rsync -a --delete --exclude .git ~/tfp/qual/recipe/ "$W/recipe/" && rm -f "$W/recipe/.gitignore"
cp "$D"/DS41-EXL3-StrixFold-vs-Loom-TP2.md "$W/docs/"; cp "$D"/{hf-post,github-announcement}.md "$W/docs/posts/"
cp "$D"/../DS41_1214/DS41-1214-*.md "$W/docs/DS41_1214/"
cp "$D"/strix-halo-post.md "$W/docs/"
git -C "$W" checkout agent/loom-dsv41-1017-2026-12-14
git -C "$L/host" diff HEAD --binary > /tmp/delta.patch && git -C "$W" apply --binary /tmp/delta.patch
git -C "$W" add -A && git -C "$W" commit -m "engine: snapshot of the working tree"
git -C "$W" checkout main
```

## Credits

- Model served today: [DeepSeek AI](https://huggingface.co/deepseek-ai) — `DeepSeek-V4.1-Flash-1017`, MIT. Next: `DeepSeek-V4.1-Flash-1214`, MIT.
- EXL3 checkpoint and quality evaluation: [Mia-AiLab](https://huggingface.co/Mia-AiLab).
- EXL3 format and engine: [turboderp](https://github.com/turboderp-org), [ExLlamaV3](https://github.com/turboderp-org/exllamav3).
- Engine lineage: [StrixFold](https://github.com/Shoestring-dev/Strixfold) / [TensorFold](https://github.com/ashhart/TensorFold).
- DGX Spark recipe: [Tech2wild](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-vLLM-DGX-Spark), MIT.
- Beebrox · ISO 13485:2016 certified (SIQ M-194) · <info@beebrox.com>
