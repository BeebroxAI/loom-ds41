# loom-ds41 · DeepSeek-V4.1-Flash-1214 on 2× AMD Strix Halo (Loom TP2)

![DeepSeek-V4.1-Flash-1214 EXL3 2.9 bpw quantization evaluation](docs/assets/1214-20261224/deepseek-v41-flash-1214-exl3-eval.webp)

<sub>Click for full-resolution lossless PNG: <a href="docs/assets/1214-20261224/deepseek-v41-flash-1214-exl3-eval.png">deepseek-v41-flash-1214-exl3-eval.png</a>. EXL3 evaluation panel by Mia-AiLab (123 held-out 4K conversations, 128,774 scored tokens, external FP8 Engram active).</sub>

![V4.1 Flash 1214 on 2× AMD Strix Halo — recipe architecture](docs/assets/1214-20261224/strix-halo-recipe.webp)

**License:** Beebrox AI's original code, scripts, tools and docs in this repository are released under the **[MIT License](LICENSE)**. Third-party code and model components (TensorFold, MiaAI-Lab, ROCm/Loom, adapter weights, etc.) keep their own licenses — see **[`NOTICE`](NOTICE)** and per-directory `LICENSE` files.

> **Standing on the shoulders of the fathers of this work:**
> - **TensorFold** — father of this inference engine. Built on [TensorFold](https://github.com/ashhart/TensorFold) (`ashhart/TensorFold`, Apache-2.0 / earlier MIT), specifically its native Zig engine and `dsv41` DeepSeek-V4.1 model family lineage via [BertholomusAI](https://github.com/bertholomus) and [StrixFold](https://github.com/Shoestring-dev/Strixfold).
> - **MiaAI (MiaAI-Lab)** — father of the quantization and recipe work that made this possible. Our weights, calibration, external Engram tables and quality reference are [Mia-AiLab's EXL3 v3 `2.9 bpw` checkpoint](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw), and our DGX Spark recipe and I/O/scheduling engineering follow [MiaAI-Lab's `DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) reference and patch series. The underlying EXL3 trellis format comes from [turboderp's ExLlamaV3](https://github.com/turboderp-org/exllamav3).

---

## What is running in production today (2026-12-30)

DeepSeek-V4.1-Flash-1214 (`EXL3 v3`, 2.92 bpw average, external ~189 GiB NVMe-resident Engram tables) served across **2× AMD Strix Halo (`gfx1151`, 128 GB unified memory each)** over **Mellanox ConnectX-5 RoCE v2** (Loom TP2, `rdma` collective transport), with **one native engine process per node** — no Python vLLM serving process.

- **Production API:** `http://192.168.88.240:18091` on `strix4` (rank 0), paired with `strix3` (rank 1).
- **Production service:** `dsv41-1214-loom-ab.service` → `pair.sh --serve-compact` in `~/loom/deepseek-v4.1-flash-1214-18091/`.
- **Engine code:** branch [`agent/ds41-18091-fp8-20261225`](https://github.com/BeebroxAI/loom-ds41/tree/agent/ds41-18091-fp8-20261225), tag **`1214-18091-prod-encoder-20261230`**. Binary SHA-256s: `tensorfold-native` `29316e48…`, `tf-dsv41-lanes` `680d287f…`.
- **Production feature set:**
  - **Engram fail-fast:** local Engram disk-read faults on either rank tear down the pair cleanly — rank 1 exits in ~0.195 s, rank 0 in ~0.935 s, in-flight HTTP errors return in ~0.36 s (vs ~30 s collective-timeout stalls before). Table row-count validation at startup (`BadEngramTable`), transactional AIO submission rollback on OOM. Greedy L1 parity unchanged: **33/33 exact** after promotion.
  - **Three reasoning modes, 3 served model IDs:** L1 (stock), L2 (`-efficient`, TinyERC3 adapter) and L3 (`-wide-t1`, `loop-1214` adapter). The adapters apply to L2 and L3 only; L1 stays bit-exact.
  - **New on 30 December:** a faster image encoder, pictures encoded in 50 ms turns while replies run, and a fix for a crash when pictures arrive during other requests.
  - **Since 25 December:** Engram projection kept in FP8, 16 MiB prefetch, a status check fix, and L4 (`-max`) switched off.
  - **DSpark speculative decoding**, native vision on rank 0 (`text_image`), 4 concurrent slots sharing a 1,048,576-token KV pool (`--context 524288`).

### Three reasoning modes: L1, L2 and L3

Pick a mode with the `model` field of each request, without a restart. L2 and L3 aim for the same answer with fewer reasoning tokens.

![L1, L2 and L3 modes](docs/assets/1214-20261225/06_modes.webp)

On 14 multi-step coding tasks, L3 used **23% fewer tokens** per solved task than L1 (95% range 12% to 36% fewer) and L2 used **16% fewer** (2% to 31% fewer). Out of 42 runs, L1 solved 40, L2 42 and L3 41, which is too close to rank them. On short tasks most of the saving comes from a few long ones, and L2's saving there could still be chance.

![L2 and L3 results](docs/assets/1214-20261225/07_l2_l3_results.webp)

### What's new on 30 December: pictures

One text reply running while full-size pictures arrive back to back:

| | 25 December | 30 December |
|---|---:|---:|
| Speed of the running reply | 4.9 tok/s | **19.0 tok/s** |
| Longest pause in that reply | 3.1 s | **0.9 s** |
| Typical picture request | 4.2 s | **2.6 s** |

Accuracy on our picture tests is about the same. This update also fixes a crash when pictures arrive during other requests, so **updating is recommended if you send pictures**. Details: [`docs/RELEASE_NOTES_1214_20261230.md`](docs/RELEASE_NOTES_1214_20261230.md)

### What was new on 25 December

![What's new on 25 December](docs/assets/1214-20261225/05_whats_new.webp)

Full numbers and test details: [`docs/RELEASE_NOTES_1214_20261225.md`](docs/RELEASE_NOTES_1214_20261225.md)

### Measured performance (BeebroxAIDash, 2026-12-24 build)

**Prefill (cache hits excluded):**

| Prompt size | Input tokens | Prefill throughput | TTFT |
|---|---:|---:|---:|
| 32K | 32,786 | **2,147.8 tok/s** | 15.49 s |
| 64K | 65,556 | **1,927.1 tok/s** | 34.24 s |
| 128K | 131,093 | **1,852.9 tok/s** | 70.98 s |

**Decode (Code workload, 200 output tokens, DSpark on):**

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---|---:|---:|---:|
| C1 | **106.1** | 106.1 | 279 ms |
| C2 | **125.1** | 65.5 | 416 ms |
| C3 | **115.3** | 41.2 | 546 ms |
| C4 | **117.9** | 33.0 | 691 ms |

![Prefill + Pagoda infographic](docs/assets/1214-20261224/01_prefill_pagoda.webp)
![Decode infographic](docs/assets/1214-20261224/02_decode.webp)
![One-process runtime infographic](docs/assets/1214-20261224/03_oneprocess.webp)

**Full writeup and assets:** [GitHub Release `1214-strix-halo-failfast-20261224`](https://github.com/BeebroxAI/loom-ds41/releases/tag/1214-strix-halo-failfast-20261224) · [`docs/strix-halo-post.md`](docs/strix-halo-post.md)

---

## Installation and configuration

**Every configuration and installation detail is documented and verified in [`docs/INSTALLATION.md`](docs/INSTALLATION.md)** — hardware/interconnect (ConnectX-5 `rocep101s0` / `enp101s0np0` IPs, MTU, RoCE v2 GID index 5), ROCm 10.0 / Zig 0.17 / Python input-venv pins, exact Hugging Face checkpoint revision and Engram shard SHA-256s, adapter URLs and SHA-256s, `prepare_inputs.sh` (including the required `ROWS=1048576` RoPE table size for 524K context), `inputs.sha256` and all `pair.sh` startup hash pins, complete `serve-1214.conf` field table and every live `TF_DS_*` / `TENSORFOLD_*` / `TF_COLL_*` environment variable, systemd unit installation, GTT/memory behavior and BeebroxAIDash integration.

Three ready-to-use deployment paths are in this repo:

| Path / resource | Contents |
|---|---|
| **[`docs/INSTALLATION.md`](docs/INSTALLATION.md)** | Step-by-step installation, all configs, all env vars, RDMA/SSD setup and troubleshooting |
| **[`deploy/1214-18091-production/`](deploy/1214-18091-production/)** | Byte-exact live `pair.sh`, `dsv41-1214-loom-ab.service`, `serve-1214.conf`, `adapters.sh`, `Makefile`, `switch.sh` with SHA-256 manifest |
| **[`runtime-oneproc/`](runtime-oneproc/)** | Source, build script and README for the self-contained one-process runtime bundle (`ds41-oneproc-runtime-20261230.tar.gz` in the [30 December release](https://github.com/BeebroxAI/loom-ds41/releases/tag/1214-strix-halo-encoder-20261230)): engine, static launchers, HIP/ROCm and verbs libraries with their GPU kernels, HIP kernel kit and SSD tweaks helper |
| **[`runtime-oneproc/ssd-tweaks.sh`](runtime-oneproc/ssd-tweaks.sh)** | NVMe/SSD settings helper (`--print` non-root, `--apply` root) |

Quick test against a running server:
```bash
curl -s http://192.168.88.240:18091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41-1214-loom-ab","messages":[{"role":"user","content":"What is 27*19?"}],"max_tokens":32,"temperature":0}'
```

---

## Repository layout and branches

| Path / branch | What it is |
| --- | --- |
| `main` | Deployment kits, transport source, production scripts, `runtime-oneproc/`, docs and posts |
| `deploy/1214-18091-production/` | Live `dsv41-1214-loom-ab.service` (`:18091`) configuration and launch scripts |
| `runtime-oneproc/` | Self-contained one-process launcher and bundle sources (MIT) |
| `kit/` | Original 1017 TP2 pair workspace: `Makefile`, `pair.sh`, HIP kernels, index/compare tests, `runtime/hip_launch.hpp` |
| `kit-1214/` | 1214 kernels, build and test targets and the `:18089` (`dsv41-1214-loom`) kit launcher/config |
| `loom-rdma/1.0.0/` | Pinned RDMA transport source (`rdma_core.zig`, `rdma_nic.zig`, `verbs.zig`, `coll.hip`), Apache-2.0 `LICENSE` and checksums |
| `recipe/` | Upstream DGX Spark recipe lineage |
| `docs/DS41_1214/` | Migration, readiness, timing, draft-selection and thermal/recovery reports (including rejected trials) |
| Branch [`agent/ds41-18091-fp8-20261225`](https://github.com/BeebroxAI/loom-ds41/tree/agent/ds41-18091-fp8-20261225) (tag `1214-18091-prod-encoder-20261230`) | Current production engine (`host/` + deployment tree): faster image encoder, 50 ms picture turns, FP8 Engram projection, L1, L2 and L3. The 25 December version is tag `1214-18091-prod-fp8-20261225` |
| Branch [`agent/ds41-18091-engram-failfast`](https://github.com/BeebroxAI/loom-ds41/tree/agent/ds41-18091-engram-failfast) (tag `1214-18091-prod-failfast-20261223`) | Earlier production engine: Engram fail-fast |
| Branch `agent/loom-dsv41-1214-2026-12-16` | Earlier 1214 engine snapshot (pre-fail-fast) |
| Branch `agent/loom-dsv41-1017-2026-12-14` | 1017 StrixFold lineage snapshot |

**Not in `main`:** model weights, Engram shards, rank caches, build output and credentials. These are downloaded from Hugging Face or generated locally with the exact commands in [`docs/INSTALLATION.md`](docs/INSTALLATION.md) — nothing relies on a private download.

## Historical 1214 baseline notes (2026-12-16)

Preserved from the initial 1214 migration for reference (pre-fail-fast, `:18089` service):

- Strix4 originally ran `dsv41-1214-loom.service` on port `18089` with DSpark, native vision and four request slots sharing a 1M-token pool.
- The non-adapters baseline used kit tag `1214-no-adapters-20261216` and engine branch `agent/loom-dsv41-1214-2026-12-16-no-adapters` (`1214-no-adapters-engine-20261216`), with up to 128 readers on large buffered Engram gathers (≥ 4,096 lookups).
- Measured then: 40.57/40.27 tok/s native short coding/prose, 98.79/53.83 with DSpark, and 1,770/2,018 tok/s for first/repeat 32K prefill ([results](docs/DS41_1214/readers-20261216T164940Z/results.json), [buffered Engram results](docs/DS41_1214/buffered-20261216T125555Z/results.json), [NVMe comparison](docs/DS41_1214/nvme-fleet-20261216T140511Z/results.json)).

## Credits and licenses

**Fathers of this work:** **[MiaAI / Mia-AiLab](https://huggingface.co/Mia-AiLab)** (EXL3 v3 quantization, checkpoint, calibration, Engram layout, quality reference and DGX Spark recipe) and **[TensorFold](https://github.com/ashhart/TensorFold)** (the native engine this fork builds on).

Additional upstreams we build on:
- **DeepSeek AI** — `DeepSeek-V4.1-Flash-1214` base model (MIT)
- **turboderp / ExLlamaV3** — original EXL3 trellis quantization format
- **BertholomusAI (Albert Lee)** — TensorFold `dsv41` DeepSeek-V4.1 model-family fork
- **StrixFold (`Shoestring-dev/Strixfold`)** — Strix Halo port lineage
- **AMD Loom / ROCm** — Loom HIP runtime and ROCm stack on `gfx1151`
- **JordiHugging** and **mixture88** — loop-adapter checkpoints (`TinyERC3`, `loop-1214`)

License summary: Beebrox AI's original contributions in this repository are MIT (`LICENSE`). TensorFold/Apache-2.0 and pre-0.6.0 MIT code, MiaAI-Lab MIT code (`host/LICENSES/MiaAI-Lab-MIT.txt`), `loom-rdma/1.0.0/` (Apache-2.0), ROCm libraries and adapter/model weights keep their respective upstream licenses; see [`NOTICE`](NOTICE).

Beebrox · <info@beebrox.com>
