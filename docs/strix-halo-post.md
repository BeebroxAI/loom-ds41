# DeepSeek-V4.1-Flash-1214 on 2× Strix Halo — one-process runtime + Engram fail-fast

![Last Light Pagoda — written by dsv41-1214-loom-ab on Strix Halo](assets/1214-20261224/04_pagoda_hero.webp)

DeepSeek-V4.1-Flash-1214 (EXL3 v3 `2.9 bpw`) serving on **2× AMD Strix Halo (`gfx1151`, 128 GB unified RAM each)** linked by **Mellanox ConnectX-5 RoCE v2** — running on Loom TP2 with **one native engine process per node**, RDMA drivers and verbs provider bundled, SSD/Engram I/O optimizations built in, Loom HIP kernel kit included, and a **vLLM-compatible OpenAI HTTP API** served inside the same process.

## Measured performance (BeebroxAIDash, 2026-12-24, `dsv41-1214-loom-ab` on Strix4 `:18091`)

### Prefill (long context, cache hits excluded)

| Prompt size | Input tokens | Prefill throughput | TTFT |
|---|---:|---:|---:|
| 32K | 32,786 | **2,147.8 tok/s** | 15.49 s |
| 64K | 65,556 | **1,927.1 tok/s** | 34.24 s |
| 128K | 131,093 | **1,852.9 tok/s** | 70.98 s |

Throughput falls only **13.7%** from 32K to 128K.

![Prefill benchmarks and Pagoda](assets/1214-20261224/01_prefill_pagoda.webp)

### Decode (Code, 200 output tokens, DSpark speculative decoding enabled)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---|---:|---:|---:|
| ×1 | **106.1** | 106.1 | 279 ms |
| ×2 | **125.1** | 65.5 | 416 ms |
| ×3 | **115.3** | 41.2 | 546 ms |
| ×4 | **117.9** | 33.0 | 691 ms |

Aggregate peaks at **C2 (125.1 tok/s)**; C3–C4 hold **115–118 tok/s** aggregate while per-stream speed divides across active streams. Single-stream 106.1 tok/s uses DSpark speculation — non-speculative decode on this engine is ~38–40 tok/s on short prompts (see the historical native table in `docs/strix-halo-post.md`).

![Decode concurrency](assets/1214-20261224/02_decode.webp)

### Raw BeebroxAIDash dashboard captures

| Prefill run | Decode run |
|---|---|
| ![BeebroxAIDash prefill](assets/1214-20261224/beebrox-dash-prefill-20261224.webp) | ![BeebroxAIDash decode](assets/1214-20261224/beebrox-dash-decode-20261224.webp) |

## One-process runtime with the stack embedded

- **One native process per node** (TP=2 across 2 physical nodes → 2 engine processes total, 1 per node): rank 0 `tensorfold-native` on Strix4 (HTTP, scheduler, tokenizer, KV cache, speculative proposer, Loom/HIP compute, RDMA) and rank 1 `tf-dsv41-lanes` on Strix3.
- **29 KB static musl launchers** (`bin/ds41-rank0`, `bin/ds41-rank1`) set `LD_LIBRARY_PATH` / `IBV_DRIVERS` / `ROCM_PATH` and call `execve(2)` into the engine ELF — the launcher disappears and the PID *is* the engine.
- **RDMA drivers bundled:** `loom-rdma` verbs transport compiled into the binary plus bundled `libibverbs.so.1` and Mellanox `libmlx5-rdmav64.so` provider (loaded via `IBV_DRIVERS`). Fabric measured on ConnectX-5: **2.66 µs** 64B write latency, **~93.7 Gb/s** QD16 duplex.
- **SSD tweaks built in (no root needed):** external ~190 GB Engram tables streamed from QLC NVMe (zero VRAM duplication), **128-reader** large-gather pool, `RowSet` protected dedup, scale warm-up (`TF_DS_SCALE_WARM=1`), L2 read-ahead overlap, buffered weight-cache `fadvise` on rank 1. Optional root sysfs helper `scripts/ssd-tweaks.sh` included.
- **Loom + HIP kit bundled:** 14 MB kernel kit in `share/hip/dsv41` (auto-supplied via `--hip-kit` on rank 1), WMMA EXL3 2.9 bpw trellis kernels, concurrent hip-graph segment scheduling.
- **vLLM relationship (explicit):** the in-process HTTP server is **OpenAI/vLLM-client compatible** (`/v1/chat/completions`, `/v1/models`, streaming, DSML tools, `/metrics`). **vLLM's Python runtime is not embedded** — the native Zig server replaces it.

![One-process runtime architecture](assets/1214-20261224/03_oneprocess.webp)

## Self-contained runtime bundle verification

Bundle: `ds41-oneproc-runtime-20261224.tar.gz` → **SHA-256 `b39f465fa38f78f0810bf4a824e7cc046e1b55b0167a72c54356f787fdd4412b`** (140 MB compressed).

Verified on strix4 on CPU only (live production never touched), under completely clean `env -i`:
1. `file` confirms both `ds41-rank0` and `ds41-rank1` launchers are `statically linked`. Executing them runs `libexec/tensorfold-native` (`usage: tensorfold-native ...`) and `libexec/tf-dsv41-lanes` (`usage: tf-dsv41-lanes ...`) respectively with zero missing-library errors.
2. `ctypes.CDLL` with `LD_LIBRARY_PATH` pointing **only** to `lib/` loaded `libamdhip64.so.7`, `libhipblas.so.3` and `libibverbs.so.1` — all 29 bundled userspace libraries (HIP, HSA, hipBLAS, Comgr, LLVM, `rocm_sysdeps`, verbs, `mlx5`) resolve internally.
3. With `IBV_DRIVERS=<bundle>/lib/libmlx5`, `ibv_get_device_list` + `ibv_open_device` + `ibv_query_device` succeeded against ConnectX-5 (`rc=0`) — proving the embedded Mellanox driver/provider works without system `/usr/lib64` verbs packages.
4. Engine ELF SHA-256s match promoted production exactly: `tensorfold-native` `8690671a4ed35e427de7ee9783798d2e5729323242cc7260ce620f4742908fee`, `tf-dsv41-lanes` `02c580ea0c465d4e6133d6cfd3ba4a2856e4e30e1c90ef59621df46129487872`.

Only the host kernel (`amdgpu`, `mlx5_core`, `/dev/kfd`, `/dev/dri`, `/dev/infiniband`), glibc and model data (weights, rank cache, external Engram tables) are external.

## Reliability promoted to production: Engram fail-fast

Fault-injection `LD_PRELOAD` tests injecting `EIO` into rank-1 Engram `pread` calls (production-promoted build):

| Scenario | Metric | Stock M2 | Fail-fast (promoted) |
|---|---|---:|---:|
| Decode EIO | Rank 1 exit | 30.96 s | **0.20 s** (0.195 s) |
| Decode EIO | Rank 0 exit | 30.96 s | **0.94 s** (0.935 s) |
| Decode EIO | HTTP stream error returned | 30.27 s | **0.36 s** |
| Prefill EIO | HTTP 500 returned to client | 5.36 s | **1.44 s** |

- Root cause fixed: rank 1 previously swallowed `ReadFailed` in `follow_refused` assuming rank 0 failed identically; rank-local Engram disk errors are local to rank 1, so rank 1 skipped its collective and rank 0 timed out.
- Fix: `error.EngramFault` + startup table row-count checks (`rowsNeeded` vs metadata `sum(primes)` — verified zero false positives on production 384M-row tables) + transactional AIO submission rollback + immediate `_exit(1)` on rank 1 before blocking collective teardown.
- Promotion gates: unit suites `test-dsv41-hip-host` and `test-server` RC=0; all 4 production model profiles verified; **greedy L1 token-hash parity 33/33 exact**. Normal L1 performance is unchanged (fail-fast touches only the error path).

## Pagoda showcase — "Last Light Pagoda"

Authored end-to-end by `dsv41-1214-loom-ab` on this Strix pair in session `01a2a54a-387d-70c1-b812-78e050e9cc75`: a single self-contained `index.html` using Three.js (loaded from CDN via import map) with **all geometry, textures, materials and shaders procedural in code**. Rendered live in Chromium (SwiftShader WebGL).

Credits: DeepSeek AI (base model `DeepSeek-V4.1-Flash-1214`, MIT) · Mia-AiLab (EXL3 v3 `2.9 bpw` quant and evaluation) · Loom / ROCm (`hrx-system`) · StrixFold / TensorFold lineage.

## Download & verify bundle

```bash
sha256sum -c SHA256SUMS.release   # or: echo "b39f465f...  ds41-oneproc-runtime-20261224.tar.gz" | sha256sum -c
tar -xzf ds41-oneproc-runtime-20261224.tar.gz
cd ds41-oneproc-runtime && sha256sum -c SHA256SUMS
cat README.md
```


---

## Historical baseline (2026-12-14 to 2026-12-16: 1017 and early 1214 bring-up)

> Everything below this divider is preserved unchanged as historical record from before the 1214 build was promoted to production. Statements below such as "1214 is not qualified" describe December 14–15 only. For the live production 1214 build (promoted fail-fast, 2,147.8 tok/s 32K prefill, 1,927.1 tok/s 64K prefill, 106.1 tok/s decode C1), see the 2026-12-24 section above.

# DeepSeek-V4.1-Flash-1214 on 2× Strix Halo — one-process runtime + Engram fail-fast

![Last Light Pagoda — written by dsv41-1214-loom-ab on Strix Halo](assets/1214-20261224/04_pagoda_hero.webp)

DeepSeek-V4.1-Flash-1214 (EXL3 v3 `2.9 bpw`) serving on **2× AMD Strix Halo (`gfx1151`, 128 GB unified RAM each)** linked by **Mellanox ConnectX-5 RoCE v2** — running on Loom TP2 with **one native engine process per node**, RDMA drivers and verbs provider bundled, SSD/Engram I/O optimizations built in, Loom HIP kernel kit included, and a **vLLM-compatible OpenAI HTTP API** served inside the same process.

## Measured performance (BeebroxAIDash, 2026-12-24, `dsv41-1214-loom-ab` on Strix4 `:18091`)

### Prefill (long context, cache hits excluded)

| Prompt size | Input tokens | Prefill throughput | TTFT |
|---|---:|---:|---:|
| 32K | 32,786 | **2,147.8 tok/s** | 15.49 s |
| 64K | 65,556 | **1,927.1 tok/s** | 34.24 s |
| 128K | 131,093 | **1,852.9 tok/s** | 70.98 s |

Throughput falls only **13.7%** from 32K to 128K.

![Prefill benchmarks and Pagoda](assets/1214-20261224/01_prefill_pagoda.webp)

### Decode (Code, 200 output tokens, DSpark speculative decoding enabled)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
|---|---:|---:|---:|
| ×1 | **106.1** | 106.1 | 279 ms |
| ×2 | **125.1** | 65.5 | 416 ms |
| ×3 | **115.3** | 41.2 | 546 ms |
| ×4 | **117.9** | 33.0 | 691 ms |

Aggregate peaks at **C2 (125.1 tok/s)**; C3–C4 hold **115–118 tok/s** aggregate while per-stream speed divides across active streams. Single-stream 106.1 tok/s uses DSpark speculation — non-speculative decode on this engine is ~38–40 tok/s on short prompts (see the historical native table in `docs/strix-halo-post.md`).

![Decode concurrency](assets/1214-20261224/02_decode.webp)

### Raw BeebroxAIDash dashboard captures

| Prefill run | Decode run |
|---|---|
| ![BeebroxAIDash prefill](assets/1214-20261224/beebrox-dash-prefill-20261224.webp) | ![BeebroxAIDash decode](assets/1214-20261224/beebrox-dash-decode-20261224.webp) |

## One-process runtime with the stack embedded

- **One native process per node** (TP=2 across 2 physical nodes → 2 engine processes total, 1 per node): rank 0 `tensorfold-native` on Strix4 (HTTP, scheduler, tokenizer, KV cache, speculative proposer, Loom/HIP compute, RDMA) and rank 1 `tf-dsv41-lanes` on Strix3.
- **29 KB static musl launchers** (`bin/ds41-rank0`, `bin/ds41-rank1`) set `LD_LIBRARY_PATH` / `IBV_DRIVERS` / `ROCM_PATH` and call `execve(2)` into the engine ELF — the launcher disappears and the PID *is* the engine.
- **RDMA drivers bundled:** `loom-rdma` verbs transport compiled into the binary plus bundled `libibverbs.so.1` and Mellanox `libmlx5-rdmav64.so` provider (loaded via `IBV_DRIVERS`). Fabric measured on ConnectX-5: **2.66 µs** 64B write latency, **~93.7 Gb/s** QD16 duplex.
- **SSD tweaks built in (no root needed):** external ~190 GB Engram tables streamed from QLC NVMe (zero VRAM duplication), **128-reader** large-gather pool, `RowSet` protected dedup, scale warm-up (`TF_DS_SCALE_WARM=1`), L2 read-ahead overlap, buffered weight-cache `fadvise` on rank 1. Optional root sysfs helper `scripts/ssd-tweaks.sh` included.
- **Loom + HIP kit bundled:** 14 MB kernel kit in `share/hip/dsv41` (auto-supplied via `--hip-kit` on rank 1), WMMA EXL3 2.9 bpw trellis kernels, concurrent hip-graph segment scheduling.
- **vLLM relationship (explicit):** the in-process HTTP server is **OpenAI/vLLM-client compatible** (`/v1/chat/completions`, `/v1/models`, streaming, DSML tools, `/metrics`). **vLLM's Python runtime is not embedded** — the native Zig server replaces it.

![One-process runtime architecture](assets/1214-20261224/03_oneprocess.webp)

## Self-contained runtime bundle verification

Bundle: `ds41-oneproc-runtime-20261224.tar.gz` → **SHA-256 `b39f465fa38f78f0810bf4a824e7cc046e1b55b0167a72c54356f787fdd4412b`** (140 MB compressed).

Verified on strix4 on CPU only (live production never touched), under completely clean `env -i`:
1. `file` confirms both `ds41-rank0` and `ds41-rank1` launchers are `statically linked`. Executing them runs `libexec/tensorfold-native` (`usage: tensorfold-native ...`) and `libexec/tf-dsv41-lanes` (`usage: tf-dsv41-lanes ...`) respectively with zero missing-library errors.
2. `ctypes.CDLL` with `LD_LIBRARY_PATH` pointing **only** to `lib/` loaded `libamdhip64.so.7`, `libhipblas.so.3` and `libibverbs.so.1` — all 29 bundled userspace libraries (HIP, HSA, hipBLAS, Comgr, LLVM, `rocm_sysdeps`, verbs, `mlx5`) resolve internally.
3. With `IBV_DRIVERS=<bundle>/lib/libmlx5`, `ibv_get_device_list` + `ibv_open_device` + `ibv_query_device` succeeded against ConnectX-5 (`rc=0`) — proving the embedded Mellanox driver/provider works without system `/usr/lib64` verbs packages.
4. Engine ELF SHA-256s match promoted production exactly: `tensorfold-native` `8690671a4ed35e427de7ee9783798d2e5729323242cc7260ce620f4742908fee`, `tf-dsv41-lanes` `02c580ea0c465d4e6133d6cfd3ba4a2856e4e30e1c90ef59621df46129487872`.

Only the host kernel (`amdgpu`, `mlx5_core`, `/dev/kfd`, `/dev/dri`, `/dev/infiniband`), glibc and model data (weights, rank cache, external Engram tables) are external.

## Reliability promoted to production: Engram fail-fast

Fault-injection `LD_PRELOAD` tests injecting `EIO` into rank-1 Engram `pread` calls (production-promoted build):

| Scenario | Metric | Stock M2 | Fail-fast (promoted) |
|---|---|---:|---:|
| Decode EIO | Rank 1 exit | 30.96 s | **0.20 s** (0.195 s) |
| Decode EIO | Rank 0 exit | 30.96 s | **0.94 s** (0.935 s) |
| Decode EIO | HTTP stream error returned | 30.27 s | **0.36 s** |
| Prefill EIO | HTTP 500 returned to client | 5.36 s | **1.44 s** |

- Root cause fixed: rank 1 previously swallowed `ReadFailed` in `follow_refused` assuming rank 0 failed identically; rank-local Engram disk errors are local to rank 1, so rank 1 skipped its collective and rank 0 timed out.
- Fix: `error.EngramFault` + startup table row-count checks (`rowsNeeded` vs metadata `sum(primes)` — verified zero false positives on production 384M-row tables) + transactional AIO submission rollback + immediate `_exit(1)` on rank 1 before blocking collective teardown.
- Promotion gates: unit suites `test-dsv41-hip-host` and `test-server` RC=0; all 4 production model profiles verified; **greedy L1 token-hash parity 33/33 exact**. Normal L1 performance is unchanged (fail-fast touches only the error path).

## Pagoda showcase — "Last Light Pagoda"

Authored end-to-end by `dsv41-1214-loom-ab` on this Strix pair in session `01a2a54a-387d-70c1-b812-78e050e9cc75`: a single self-contained `index.html` using Three.js (loaded from CDN via import map) with **all geometry, textures, materials and shaders procedural in code**. Rendered live in Chromium (SwiftShader WebGL).

Credits: DeepSeek AI (base model `DeepSeek-V4.1-Flash-1214`, MIT) · Mia-AiLab (EXL3 v3 `2.9 bpw` quant and evaluation) · Loom / ROCm (`hrx-system`) · StrixFold / TensorFold lineage.

## Download & verify bundle

```bash
sha256sum -c SHA256SUMS.release   # or: echo "b39f465f...  ds41-oneproc-runtime-20261224.tar.gz" | sha256sum -c
tar -xzf ds41-oneproc-runtime-20261224.tar.gz
cd ds41-oneproc-runtime && sha256sum -c SHA256SUMS
cat README.md
```


---

## Historical baseline (2026-12-14 to 2026-12-16: 1017 and early 1214 bring-up)

> Everything below this divider is preserved unchanged as historical record from before the 1214 build was promoted to production. Statements below such as "1214 is not qualified" describe December 14–15 only. For the live production 1214 build (promoted fail-fast, 2,147.8 tok/s 32K prefill, 1,927.1 tok/s 64K prefill, 106.1 tok/s decode C1), see the 2026-12-24 section above.

# DeepSeek-V4.1-Flash EXL3 on 2× AMD Strix Halo — Loom TP2 over Mellanox RoCE

Serving **DeepSeek-V4.1-Flash-1017** (`EXL3 1.6.2`, `2.90 bpw`) on two AMD Strix Halo boxes (Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 128 GB unified memory each) linked by a direct **Mellanox ConnectX RoCE v2** pair, through an OpenAI-compatible API. The engine is [Loom](https://github.com/ROCm/hrx-system) (`hrx-loom` 0.3.0) with the `dsv41` HIP family, built on [StrixFold](https://github.com/Shoestring-dev/Strixfold) / [TensorFold](https://github.com/ashhart/TensorFold).

![Two Strix Halo boxes running DeepSeek-V4.1-Flash EXL3 as one tensor-parallel pair over a Mellanox RoCE link](assets/strix-halo-recipe.jpg)

- **API:** OpenAI-compatible at `http://<head>:18083/v1` — thinking on/off, DSML tool calls, streaming usage, DSpark speculative decoding with a `draft: false` bypass per request.
- **Engine:** Loom `native-hip` build of the `dsv41` family, TP=2 (one rank per box), RDMA collectives over `roce` with 4 × 20,544 KiB slots, IPv4 GID 5, verbs MTU 4096.
- **Context:** default 1,048,576-token pool in **two 524,288-token slots** (524,270 usable each). Deepest context populated in the cited runs: **65,539 tokens**. No 512K throughput claim is made here — that case is not yet populated.
- **Weights:** 196.27 GiB EXL3 core + 189.13 GiB of external FP8 Engram tables (shards 47–48, memory-mapped from NVMe, not duplicated into the pack); ~98.9 GiB of rank-local weight data per box.
- **Measured against stock:** every rate below is a matched A/B against StrixFold, predicate reference and targetted benchmark — on the same checkpoint, same inputs, greedy, thinking off, warm-ups excluded.
- **One command:** `TF_DS_DSPARK=1 TF_DS_POLICY=auto ./pair.sh --serve` starts both ranks under one memory-capped scope; losing either rank or the SSH link ends both.
- **Model source:** the served pack is [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) @ `c178a012`, of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017). The next pack is [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) @ `8aa45ea4`, of [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214); its quantization accuracy is published in [Mia-AiLab's quality evaluation](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw#quality-evaluation-vs-source-weights-123-held-out-4k-conversations).
- **1214 status:** built and measured on the second pair (Strix4 head, Strix3 worker) — see *The 1214 build on the new pair*. It is **not qualified** and does not serve users yet; this pair keeps running 1017.

---

## Performance

Measured on our pair (`strix2` rank 0 + `strix1` rank 1, ConnectX RoCE v2, MTU 9000, single link, no stripe), run `live-ab-1797249316`, 2026-12-14. C1 is one session, C2 is the aggregate of two concurrent sessions. Medians of six batches per cell.

### Decode · tok/s, Loom against stock StrixFold

| Workload | StrixFold | **Loom** | Gain | TTFT | DSpark acceptance |
|---|---:|---:|---:|---:|---|
| Native coding C1 | 32.69 | **40.14** | **+22.8%** | 223 ms | — |
| Native prose C1 | 32.41 | **39.77** | **+22.7%** | 202 ms | — |
| Native coding C2 | 57.59 | **64.43** | +11.9% | 331 ms | — |
| Native prose C2 | 51.88 | **57.04** | +10.0% | 293 ms | — |
| DSpark coding C1 | 86.13 | **95.48** | +10.9% | 228 ms | 91.5%, 5.39 tok/round |
| DSpark prose C1 | 46.68 | **49.87** | +6.8% | 204 ms | 58.7%, 2.17 tok/round |
| DSpark coding C2 | 104.78 | **109.89** | +4.9% | 342 ms | 96.2%, 4.94 tok/round |
| DSpark prose C2 | 71.70 | **76.86** | +7.2% | 302 ms | 64.2%, 2.24 tok/round |

Only short native C1 clears +20% consistently. C2 scales less well, and high code acceptance does not translate into proportional throughput. Prose drafts land 2.2 tokens a round against 4.9–5.4 on code.

### Prefill · prompt tok/s

| Mode | StrixFold | **Loom** | Gain |
|---|---:|---:|---:|
| Native, warmed 2K | 1,691.5 | **1,890.0** | +11.7% |
| Native, warmed 8K | 1,829.2 | **2,087.1** | +14.1% |
| Native 16K | 1,593.1 | **2,033.0** | +27.6% |
| Native 64K | 1,514.5 | **1,777.0** | +17.3% |
| DSpark 2K | 1,112.5 | **1,400.4** | +25.9% |
| DSpark 8K | 872.4 | **1,751.6** | +100.8% |
| DSpark 16K | 1,220.9 | **1,789.8** | +46.6% |
| DSpark 64K | 1,083.3 | **1,338.6** | +23.6% |

The DSpark 8K gain is one observation with heavy host swap on the stock side (9,736 pages out); treat it as diagnostic, not as a stable +100%.

### Long context · decode after 65,539 input tokens, 48 outputs

| Mode | Stock | **Loom** | Gain |
|---|---:|---:|---:|
| Native 64K | 31.62 | **37.52** | +18.7% |
| Draft off, resident 64K | 30.32 | **36.29** | +19.7% |
| DSpark 64K | 39.19 | 35.93 | −8.3% |

Speculation is not free at depth: on the two-run median DSpark was slower than stock after a 65K prompt, and slower than native Loom in one trial. The order flipped on repeat, so we report both.

### Link · isolated RoCE, median of three `ib_write_bw` trials

| Bytes | Queue depth | Result |
|---|---:|---|
| 64 B latency | 1 | 2.67 µs |
| 20 KiB latency | 1 | 9.15 µs |
| 120 KiB latency | 1 | 26.24 µs |
| 20 KiB duplex sum | 1 | 30.14 Gb/s |
| 20 KiB duplex sum | 16 | **93.64 Gb/s** |
| 4 MiB duplex sum | 1 | 93.22 Gb/s |
| 20 MiB duplex sum | 1 | 91.56 Gb/s |
| 20 MiB one-way | 1 | 46.01 Gb/s |

Rates are per direction; duplex figures are the sum of both. Zero retransmissions, CRC errors, packet-sequence errors, timeouts or discards.

### What the engine actually puts on the wire

| Phase | RDMA used | Share of unicast | Reference used |
|---|---:|---:|---:|
| Decode, native C1 | 0.95 Gb/s | — | 2.1% |
| Decode, DSpark C2 | 2.63 Gb/s | — | 5.7% |
| Prefill 8K | 14.35 Gb/s | 94.3% | 31.3% |
| Prefill 64K | 11.70 Gb/s | 94.3% | 25.6% |

Decode is latency-bound and leaves the link nearly idle; prefill is where the fabric earns its keep. Engram gathers are the large exchange: a 25 MiB gather is why the collective slot is 20,544 KiB.

### Memory

| Quantity | Per rank |
|---|---:|
| Rank weight data | 98.90 GiB |
| Engine peak at health probe | 99.0–104.1 GiB |
| Peak GTT | 99.85 / 101.80 GiB (rank 0 / rank 1) |
| Minimum host memory available | 6.6–12.3 GiB |
| Scope cap | `MemoryMax=111G`, `MemorySwapMax=0` |
| KV cost, 8K → 1M context | +1.9 GiB per rank (arena 3.3 → 5.2 GiB) |

## The 1214 build on the new pair (Strix4 head + Strix3 worker)

![DeepSeek-V4.1-Flash 1214 benchmark scores as published by DeepSeek, and Terminal-Bench 4.1 against the field](assets/dsv41-1214-benchmarks.jpg)

Run `bench-20261215T013747Z`, 2026-12-15: checkpoint `8aa45ea4` (EXL3 v3 `2.9 bpw`), bundle `787f1ff4`, model id `dsv41-1214-loom`, TP2 over RDMA with 4 × 25,664 KiB collective slots, sparse indexer on. **`Stock` is StrixFold on the same 1214 weights on the same pair; `prior` is the Loom 1017 build on Strix1 + Strix2.** Greedy, thinking off, six batches per cell, warm-ups excluded.

| Workload | Stock StrixFold | Loom 1017 (prior) | **Loom 1214** | vs stock | vs prior |
|---|---:|---:|---:|---:|---:|
| Native coding C1 | 33.19 | 40.85 | **38.45** | +15.9% | −5.9% |
| Native prose C1 | 32.81 | 40.08 | **38.33** | +16.8% | −4.4% |
| Native coding C2 | 58.03 | 66.00 | **63.24** | +9.0% | −4.2% |
| Native prose C2 | 52.00 | 59.44 | **57.15** | +9.9% | −3.9% |
| Native after 65,539 tokens | 31.91 | 36.83 | **36.49** | +14.3% | −0.9% |
| DSpark coding C1 | 90.10 | 97.20 | **95.51** | +6.0% | −1.7% |
| DSpark prose C1 | 47.42 | 52.12 | **47.85** | +0.9% | −8.2% |
| DSpark coding C2 | 106.08 | 131.91 | **126.08** | +18.9% | −4.4% |
| DSpark prose C2 | 72.93 | 77.55 | **65.15** | −10.7% | −16.0% |
| DSpark after 65,539 tokens | 39.47 | 39.69 | **50.07** | +26.9% | +26.2% |

Prefill, prompt tok/s:

| Cell | Stock | Loom 1017 | **Loom 1214** | vs stock | vs prior |
|---|---:|---:|---:|---:|---:|
| Native 2K warmed | 1,727.6 | 1,872.6 | **1,790.7** | +3.7% | −4.4% |
| Native 8K warmed | 1,915.9 | 2,072.9 | **1,952.4** | +1.9% | −5.8% |
| Native 16K | 1,778.7 | 1,309.0 | **1,961.4** | +10.3% | +49.8% |
| Native 64K | 1,567.2 | 1,781.1 | **1,942.4** | +23.9% | +9.1% |
| DSpark 2K | 1,314.5 | 1,472.7 | **408.7** | −68.9% | −72.3% |
| DSpark 8K | 1,688.2 | 1,952.3 | **667.6** | −60.5% | −65.8% |

**Measured, not qualified.** The gate is +20% over matched stock with no native regression. Three things fail it today: native decode sits 4–6% **below** the 1017 Loom build — the dense FP16 Engram and compressor projections cost more bandwidth than the 2.5-bit experts save — DSpark prose C2 is −10.7% against stock, and DSpark short prefill collapses to 409–668 tok/s. The identity ledger flags 22 rows across 128 requests and 8,848 generated IDs. Nothing in these tables is a release claim; the pair runs a trial service on a loopback bench endpoint, and Strix1 + Strix2 still answer users on 1017.

Memory and fabric on the new pair: peak GTT 101.0 / 101.3 GiB per rank native, 104.8 / 105.1 with DSpark; host memory available 15.2 GiB native and 11.1 GiB with DSpark, where 10,883 pages swapped out — the drafter arm is the tight one, the native arm swapped nothing. Link: 2.66 µs at 64 B, 93.66 Gb/s duplex at 20 KiB QD16, 46.01 Gb/s one-way at 20 MiB, ECN marking active (5.99 M packets marked on the native arm), 6 adaptive retransmissions, zero pause frames.

The pair runs one `serve-1214.conf`, identical on both ranks — the launcher hashes it and refuses a mismatch:

| Setting | Value |
|---|---|
| Ranks | `WORLD=2`, `RANK0_HOST=strix4` (head, API), `RANK1_HOST=strix3`, `MASTER_IP=10.10.10.104` |
| Transport | `TRANSPORT=rdma`, `COLL_KIND=rdma`, `RDMA_IFNAME=enp101s0np0`, `RDMA_GID=5`, `TP_PORT=29741` |
| Collective ring | `COLL_SLOT_KIB=25664`, `COLL_STAGING=dma`, `COLL_PROXY_CPU=6`, `COLL_RTO_MIN_US=8000` |
| Stall tolerance | `COLL_PROGRESS_MS=30000`, `COLL_GPU_WAIT_S=60`, `COLL_GPU_WARN_S=2` |
| CPU pinning | `ENGINE_CPUS=0-5,8-21,24-31` |
| Deployment | `~/tfp-1214/deploy/0145d7f1e594`, kit `native-hip/share/tensorfold/hip/gfx1151/dsv41` |
| Bundle | `inputs-tp2-8aa45ea4`, manifest SHA-256 `787f1ff4…`, pool 524,288 per rank, rank caches byte-verified on both hosts |
| Engram | `~/models/tf-port/1214/ds1214-engram`, the two official 1214 shards checked against pinned hashes |
| Runtime | HIP 7.15.26333 / clang 23 (user ROCm 10.0), Fedora 45, kernel 7.3.8, `amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856` |

![Mia-AiLab's accuracy evaluation of this quantization: KL divergence and top-1 agreement against the source weights across 123 held-out 4K conversations](assets/dsv41-1214-quality-mia.jpg)

The quantization itself is not the open question: Mia-AiLab's teacher-forced evaluation reports `0.01014` nats overall KL and `97.13%` top-1 agreement against the source weights ([full per-domain table](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw#quality-evaluation-vs-source-weights-123-held-out-4k-conversations)). The open work is the engine: 2.5-bit expert kernels on the fast paths, efficient FP16 Engram projections, and the DSpark prefill regression above.

---

## Requirements

### Hardware

| Item | Requirement |
|---|---|
| Two Strix Halo boxes | AMD Ryzen AI Max+ 395, Radeon 8060S (`gfx1151`), 128 GB unified memory (MS-S1 MAX, Ryzen AI Halo, Framework Desktop, Minisforum, Beelink GTR9 Pro all run this stack) |
| Storage per node | ~510 GB free NVMe: 197 GB checkpoint + 203 GB Engram + ~106 GB rank bundle, plus working room |
| Inter-node link | Mellanox ConnectX with `mlx5_core`, direct cable or a switch, 100 GbE, RoCE v2. Ours: ConnectX-5 (`MT27800`), firmware `16.35.1012`, PCIe Gen4 ×4, Ethernet MTU 9000, verbs MTU 4096 |
| Host RAM headroom | ~110 GiB usable per node after the GPU carve-out; the rank needs 98.9 GiB resident |
| Access | Key-based SSH from the head to the worker, with correct user mapping between the two boxes |

### Software

| Component | Version / source |
|---|---|
| OS | Fedora (x86-64), kernel 6.18+ |
| Kernel parameters | `amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856` |
| GPU stack | ROCm 10.0 / HIP 7.15 (user-space install, e.g. `~/opt/rocm-10.0`; hipcc, rocBLAS/hipBLASLt for `gfx1151`) |
| Engine | [Loom SDK](https://github.com/ROCm/hrx-system) `hrx-loom` 0.3.0 (`loom-compile`, `loom-check`) |
| Model family | `dsv41` HIP family from this workspace, on [StrixFold](https://github.com/Shoestring-dev/Strixfold) `0145d7f` (TensorFold fork) |
| Build toolchain | Zig **0.17.0**, C++20 (`hipcc`), GNU Make |
| Python | 3.13 venv from `tools/dsv41-hip/requirements-inputs.lock.txt` (NumPy 2.3.5, tokenizers 0.22.1, CPU PyTorch 2.9.0), installed `--no-deps --require-hashes` |
| Kernel kit | Triton AOT kit for `gfx1151` (280 variants, 202 distinct) |
| RDMA | `rdma-core`, `libibverbs`, `libibverbs-utils`, `rdma-core-devel`, `perftest`, `iproute`, `ethtool` |
| Weights | `LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` @ `c178a012` + the two Engram shards of `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e10`; `huggingface_hub` (`hf`) with `HF_XET_HIGH_PERFORMANCE=1` |
| Limits | `ulimit -l unlimited` (and `LimitMEMLOCK=infinity` in systemd); `/dev/infiniband/uverbs0` readable by the serving user |

The RoCE transport is compiled in only when the verbs headers are present at build time. Install `rdma-core-devel` **before** building, or rebuild.

---

## Quick start

### 1. Mellanox RoCE on both nodes

```sh
# Fedora / RHEL
sudo dnf install rdma-core libibverbs libibverbs-utils rdma-core-devel perftest iproute ethtool

# driver, firmware, PCIe width — record what you have
lspci | grep -i mellanox
sudo lspci -vv -s <bus:dev.fn> | grep -E 'LnkCap|LnkSta'
ethtool -i enp101s0np0            # driver mlx5_core, firmware 16.35.1012

# link up, jumbo, addressing (head 10.10.10.102 / worker 10.10.10.101 in our layout)
sudo ip link set enp101s0np0 mtu 9000 up
sudo ip addr add 10.10.10.102/24 dev enp101s0np0     # other node: .101

# confirm the port and find this node's RoCE v2 GID index
ibv_devinfo -v | grep -E 'hca_id|state|link_layer|active_mtu'   # PORT_ACTIVE, Ethernet, 4096
rdma link
DEV=rocep101s0; PORT=1
for f in /sys/class/infiniband/$DEV/ports/$PORT/gids/*; do
  i=${f##*/}
  printf '%s %s %s\n' "$i" "$(cat $f)" \
    "$(cat /sys/class/infiniband/$DEV/ports/$PORT/gid_attrs/types/$i 2>/dev/null)"
done   # pick the RoCE v2 entry that maps to this node's address; ours is GID 5

# memlock for the serving user
echo '@users soft memlock unlimited' | sudo tee /etc/security/limits.d/rdma.conf
```

Baseline before touching the engine — save every output:

```sh
ib_write_lat -d $DEV -x 5 -F                 # worker
ib_write_lat -d $DEV -x 5 -F 10.10.10.101    # head
ib_write_bw -d $DEV -x 5 -F -s 2097152 -q 16 --report_gbits
```

Pass: ~2.7 µs at 64 B, and bandwidth at the PCIe ceiling of the slot. A ConnectX-5 at Gen3 ×4 caps near 3.5 GB/s one-way; ours runs Gen4 ×4 and does 46 Gb/s one-way at 20 MiB.

### 2. Build (on the worker, which is also the build box)

```sh
git clone https://github.com/Shoestring-dev/Strixfold ~/tfp/src/TensorFold
cd ~/tfp/src/TensorFold
uv venv ~/venvs/tfp-inputs --python 3.13 --seed
~/venvs/tfp-inputs/bin/python -m pip install --no-deps --require-hashes \
    -r tools/dsv41-hip/requirements-inputs.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
tools/dsv41-hip/zig_build.sh install
tools/dsv41-hip/zig_build.sh test test-dsv41-hip-host native-hip dsv41-hip-gpu-test \
    -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151          # expect 149/149
tools/dsv41-hip/run_gpu_tests.sh                        # needs the GPU free
```

The Loom lane adds the compiled artifacts of this workspace:

```sh
cd ~/loom/deepseek-v4.1-flash
make ranks        # loom-compile the Loom kernel + hipcc the decode/prefill kit, then build both rank plans
make check        # host-side checks against the reference
```

### 3. Weights and rank caches

```sh
HF_XET_HIGH_PERFORMANCE=1 hf download LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw \
    --revision c178a01284fc5c0e859d8668cffaac81ca8f4042 --local-dir ~/models/tf-port/libertai-2.9bpw
HF_XET_HIGH_PERFORMANCE=1 hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
    --include "model-00047-of-00048.safetensors" "model-00048-of-00048.safetensors" \
    --local-dir ~/models/tf-port/ds1017-1bae0e10

tools/dsv41-hip/prepare_inputs.sh ~/models/tf-port/libertai-2.9bpw \
    ~/models/tf-port/ds1017-1bae0e10 ~/models/tf-port/inputs-tp2-c178a012 1048576
```

`ROWS=1048576` is the hard cap (`max_position_embeddings`; 1,048,625 is refused), so the largest serveable context is 1,048,527. Preparation reads ~1 TB and writes ~213 GB, takes 34 min with free RAM and 1–3 h under load, refuses a non-empty output directory, and writes `inputs_manifest.json` whose SHA-256 is the bundle pin. Keep the `*.rope-reference.json` sidecar beside the bundle and copy it to every node — verification needs it whenever `ROWS` is not the shipped 65,536.

### 4. Deploy, verify, serve

```sh
# rank binaries to both nodes
C=$(git rev-parse HEAD)
tools/dsv41-hip/deploy_rank0.sh --host <head>   --bin zig-out/bin --bin-commit $C \
    --native zig-out/native-hip --ds-kit ~/models/tf-port/inputs-tp2-c178a012/kit
tools/dsv41-hip/deploy_rank0.sh --host local    --bin zig-out/bin --bin-commit $C \
    --native zig-out/native-hip --ds-kit ~/models/tf-port/inputs-tp2-c178a012/kit

# on EACH node, ~10 min per node
TFP_BIN=$HOME/tfp/deploy/current/bin ./verify_inputs.sh ~/models/tf-port/inputs-tp2-c178a012 <0|1> \
    ~/models/tf-port/libertai-2.9bpw ~/models/tf-port/ds1017-1bae0e10 <BUNDLE_SHA256> 8192 \
    -- --rope-reference ~/models/tf-port/inputs-tp2-c178a012.rope-reference.json

# start the pair (run from the worker)
TF_DS_DSPARK=1 TF_DS_POLICY=auto TF_DS_STABLE_GTT=1 TF_DS_HC_INLINE=1 TF_DS_INTERACTIVE=1 \
    ./pair.sh --serve
curl http://<head>:18083/health
```

`./pair.sh` with no argument inspects both machines and runs nothing; `--dry-run` prints the resolved launch; `--serve-compact` exchanges block winners instead of logits on unconstrained greedy decode. Both ranks take `/var/tmp/halo-gpu.lock`, run under `systemd-run --user --scope -p MemoryMax=111G -p MemorySwapMax=0`, and die together if either rank or the SSH link is lost.

---

## Main settings

Engine switches (environment to `pair.sh`):

| Setting | Default | What it does |
|---|---|---|
| `TF_DS_DSPARK` | `0` | Load the DSpark drafter on both ranks. `draft: false` bypasses it per request |
| `TF_DS_POLICY` | `off` | Draft policy `trace` / `calibrate` / `suffix` / `auto`; `auto` is the serving default |
| `TF_DS_STREAMS` | `1` | Concurrent sessions, 1 or 2. Two sessions share the 1M pool as 2 × 524,288 |
| `TF_DS_LONG` | `0` | 512K pool and context with exact sparse prompt and parallel top-k; also sets `INDEX_TOPK` and `SPARSE_INDEX` |
| `TF_DS_INDEX_TOPK`, `TF_DS_SPARSE_INDEX` | from `TF_DS_LONG` | Sparse indexer paths |
| `TF_DS_HC_INLINE` | `0` | Two-launch residual mix (hyper-connection inline) |
| `TF_DS_STABLE_GTT` | `0` | Avoid movable ROCr allocations — set this on a box that also drives a display |
| `TF_DS_SCALE_WARM` | `0` | Trade launch I/O for fewer cold first-layer Engram misses |
| `TF_DS_INTERACTIVE` | `0` | Interactive profile; not combinable with `TF_DS_STREAMS=2` |
| `TF_COLL_SLOTS`, `COLL_SLOT_KIB` | 4 × 20,544 KiB | RDMA collective ring; the 25 MiB Engram gather is what sets the slot size |
| `COLL_KIND` | `rdma` | Transport for the TP collectives; `tcp` is the fallback and must be explicit |
| `COLL_PROGRESS_MS`, `COLL_GPU_WAIT_S` | 30,000 / 60 | Collective stall tolerance. The stock 2,000 ms took the whole pair down on 150K+ prefills during memory reclaim |
| `MEMORY_LIMIT_GB`, `MEMORY_RESERVE_GIB` | 110 / 6 | The default reserve (1/10 of RAM) leaves 97.8 GiB, below the 98.9 GiB of weights, and the rank exits at load |
| `SERVE_HOST`, `SERVE_PORT` | `0.0.0.0`, `18083` | Bind the API on the management LAN so the fleet dashboard can poll it |
| TP control / data ports | 29741 / 29757 | Dedicated peer addresses only; the protocol has no authentication |
| RoCE | UDP 4791, GID 5, MTU 9000 / verbs 4096 | Fabric settings; both ranks must agree |

Serving config lives in one identical `serve.conf` on both nodes (`RANK0_HOST`, `RANK1_HOST`, `MASTER_IP`, `BUNDLE_SHA256`, `CONTEXT`, `STREAMS`, `PARALLEL`, `MODALITIES`, `VISION_DIR`, `MAX_IMAGES`, `VERIFY_REPORT=1`); the ranks compare config hashes at startup and refuse a mismatch.

---

## Gotchas that cost us time

1. `BUNDLE_SHA256` is pinned to the bundle you built. Any `ROWS` change alters the manifest hash and the launcher refuses until you repin.
2. `prepare_inputs` caps `ROWS` at `max_position_embeddings`; plan for 1M + 49 and it fails.
3. Default `MEMORY_RESERVE_GIB` does not fit a 98.9 GiB rank on a 124 GiB box. Set 6.
4. `verify_inputs` needs both `TFP_BIN` and `--rope-reference <sidecar>` whenever `ROWS` ≠ 65,536.
5. A collective stall longer than the deadline takes **both** ranks down (`Timeout` on rank 1, `PeerLost` on rank 0, nothing restarts). It is memory reclaim, not the link: 110 GiB ranks on a 124 GiB box with ~400 GB of weights mapped in place. The raised stall tolerance rides it out — verified across two concurrent 425K-token prefills with no warnings.
6. The first request after start is slow (HIP graph warmup). Not a regression.
7. Strix Halo SMU can wedge under mixed GPU + NVMe load. Keep a watchdog unit on serving boxes and check its policy before handing the GPU over.
8. Bind the API to the wired management address and restrict the control plane. Do not expose the model on Wi-Fi, and do not disable the firewall to make a port reachable.
9. Both nodes must run the same build. Stop both, rebuild both, compare tree hashes, start the worker before the head.

---

## Repository layout

```
pair.sh                     launch both ranks: preflight, GPU lock, scoped env, teardown
Makefile                    loom kernel + HIP kit build, rank plans, checks, comparison
kernels/                    exl3.py (Loom source), decode/prefill/experts/index/greedy HIP
runtime/hip_launch.hpp      HIP launch shim
tests/                      index and compare harnesses (C++ + Python)
host/                       StrixFold/TensorFold checkout: zig/src/families/dsv41,
                            zig/kernels/hip/dsv41, tools/dsv41-hip
docs/                       matched A/B protocol and results, migration and readiness notes
```

Reproduce the comparison: the protocol, the arm order, the scoring contract and the offline replay commands are in [`docs/DS41-EXL3-StrixFold-vs-Loom-TP2.md`](docs/DS41-EXL3-StrixFold-vs-Loom-TP2.md). The tables above are a frozen reference, not substitute data for a new build.

---

## License & Credits

- **Model:** [DeepSeek AI](https://huggingface.co/deepseek-ai) — `DeepSeek-V4.1-Flash-1017` and `DeepSeek-V4.1-Flash-1214`, MIT.
- **EXL3 weight format:** [turboderp](https://github.com/turboderp-org) — [ExLlamaV3](https://github.com/turboderp-org/exllamav3), MIT; credited in the kernel files.
- **1017 EXL3 pack (served today):** [LibertAIDAI](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) @ `c178a012`.
- **1214 EXL3 v3 pack and its quality evaluation:** [Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) — [Mia's AI Lab](https://x.com/MiaAI_lab).
- **Engine:** [Loom SDK](https://github.com/ROCm/hrx-system) (`hrx-loom`), Apache-2.0 WITH LLVM-exception.
- **TensorFold:** Ash Hart and the TensorFold contributors, Apache-2.0. **DeepSeek-V4.1 family:** Bertholomus AI (Albert Lee). **StrixFold:** [Shoestring-dev](https://github.com/Shoestring-dev/Strixfold) ([@Shoestring_Dev](https://x.com/Shoestring_Dev)), the HIP backend and Strix Halo kernels.
- **Deployment, RoCE transport work and every measurement on this page:** BeebroxAI · Beebrox, ISO 13485:2016 certified (SIQ M-194) · <info@beebrox.com>.
