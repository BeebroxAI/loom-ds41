# DS41 Loom TP2 — Full Prefill Profile, Connected Processes, Saturation and Optimisation Roadmap (2026-12-23)

**Pair:** strix4 (`rank 0`, `tensorfold-native`, `:18091` production / `:18143` loopback test) + strix3 (`rank 1`, `tf-dsv41-lanes`), TP2, gfx1151, RDMA ConnectX-5 100 Gb/s (`rocep101s0`, PCIe Gen4 x4).
**Production state:** promoted **M2** binaries (`tensorfold-native 8449496b…`, `tf-dsv41-lanes e9c53358…`), restored and healthy on `:18091` after every loopback window.
**Goal:** raise cold uncached **64K prefill from ~1,550–1,650 tok/s to 2,400 tok/s** (`65,536 / 2,400 = 27.31 s`; `64,000 / 2,400 = 26.67 s`).

---

## 1. Executive summary

1. **True cold prefill is far below the earlier 10–30k tok/s figures — those measured cached-prefix tails.** With `cache_prompt:false` ignored by the server and `cached_tokens` enforced `< 64` (actual `0` on timed runs) on pairwise-disjoint real-text prompts, measured cold prefill on current M2 is:
   - **2K:** median **1,357 tok/s** (1,339–1,461), mean time ~1.5 s
   - **8K:** median **1,763 tok/s** (1,750–1,802), mean time ~4.6 s
   - **32K:** median **1,812 tok/s** (range 1,231–1,865 — wide I/O-driven variance), mean time ~18–26 s
   - **64K:** median **1,654 tok/s** (4 solo runs: **36.72 s / 1,785 t/s**, **36.99 s / 1,772 t/s**, **42.63 s / 1,537 t/s**, **43.77 s / 1,498 t/s** → median of those four = **39.81 s = 1,646 tok/s**). M1 loopback baseline in the same harness: 64K median **1,587 tok/s** (range 1,242–1,617).
2. **M2's WMMA `dense_f16_mm` replacement barely touches production prefill compute.** Attention linears (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`) are **EXL3 `k2=10` (5 bpw)** run through `exl3.gemm` (kit trellis WMMA kernel), and MoE experts are **EXL3 `pf` kernels** (`native_pf_gate*` + `exl3.pf_experts.down*` + `exl3.pf_experts.combine`). `dense_f16_mm` serves only `dense_f16` auxiliary matrices, so prefill compute time is essentially unchanged from M1.
3. **Two separable problems, with different physics:**
   - **(a) Engram NVMe read variance (+5–7 s on half of prompts).** Non-Engram GPU work is **remarkably constant across solo runs: 34.47–34.57 s** on rank 1 and **33.94–35.00 s** on rank 0. Engram phases swing from **1.70 s → 9.19 s** per rank (`eg_rows` `0.58 → 7.91 s` on rank 0 and `x_engram` `1.02 → 7.22 s` on rank 1 — one rank stalls on QLC NVMe reads and the other rank stalls in the cross-node Engram exchange). This is what separates **36.7 s (1,785 t/s)** from **43.8 s (1,497 t/s)**.
   - **(b) A hard ~34 s GPU-compute floor.** Even with Engram reads completely free, current GPU compute alone sits at **~34.3–34.8 s (~1,880–1,910 tok/s)** — short of 27.3 s (2,400 t/s). Getting to 2,400 tok/s requires **both** eliminating Engram stalls **and** cutting ~7 s of GPU kernel time.
   - **First-wave host/overlap fixes were tested and honestly rejected (§10–§11):** prompt O_DIRECT weights (1,295 / 1,405 t/s), per-layer read-ahead flag-wait (1,771 t/s buffered vs 1,815 t/s window baseline), MoE joint-all shared expert (1,725 vs 1,784 t/s, L1 33/33 PASS), and rank-1 plain weight cache (solo flat at 1,789 t/s, concurrency dropped to 1,209 t/s with ITL p95 3,239 ms) all failed to beat M2 baselines. All reverted; production stayed untouched on M2 throughout. Window-to-window clean M2 cold 64K medians were **1,784–1,832 tok/s** (36.7–36.1 s), with individual runs up to **1,856 tok/s** and occasional QLC Engram stall runs down to **1,215–1,257 tok/s**.
   - **Second-wave kernel/chunk candidates P6 and P5 also tested and not promoted (§12):** P6 (`chunk_rows=4096` with `nm=64` and widened bit-exact native `place`) cut `moe_prod` by ~1.4 s per 64K as predicted on strix1, but regressed loopback cold 64K to **1,157 t/s median** (cleanest run 1,728 t/s) and decode ITL p95 under concurrency to **8,663 ms** because larger chunks lose TP collective overlap and suffer 10–31 s `x_engram` stalls. P5 (LDS-union `sparse_attn`, 2 blocks/WGP, **bit-exact** on all shapes) only sped up `sparse_attn` by ~1–4% on strix1 and was neutral within noise on loopback clean runs (1,824 vs 1,800 t/s clean median). Production remains on promoted M2.
4. **Engram I/O starvation is not raw SSD bandwidth — it is page-cache / QLC / software-cache behaviour:**
   - Storage is a **Kingston OM8TAP4 PCIe 4 NVMe (QLC flash, DRAM-less)** behind **LUKS** (`nvme0n1p3`), temps cool (composite ~30 °C, NAND ~77–80 °C, no thermal throttle).
   - Live prefill extracts only **17K–32K physical IOPS (~90–187 MB/s)** with `ms_reading/reads` latency of **1.28–1.59 ms** (and **4.2–6.1 ms** on strix4 during slow runs) at 100% disk busy, while **~45K additional `pread` syscalls/s hit page cache** (`syscr` ~60–68K/s vs physical IOPS ~23K/s). CPU demand is only **~1.4–2.1 cores total**.
   - A read-only standalone O_DIRECT random-4K probe on the exact Engram file reached **128K IOPS at 32 threads and 159K IOPS at 64 threads on strix4** and **65K–83K IOPS on strix3** — **3–6× more random-read throughput than live prefill achieves**.
5. **Contrary to the usual assumption, prefill GPU `busy_percent` reads 93–100% and draw is ~130 W / sclk ~2,540 MHz during prefill** (gfx `gpu_busy_percent` counts any engine activity over the window, not kernel occupancy). True GPU-event stream intervals (`zip_clocks`) are the reliable phase attribution.

![64K phase breakdown and cold prefill ladder](figures-2026-12-23/fig_pf_64k_breakdown_and_ladder.png)

---

## 2. What was measured and how

Four loopback windows were run on the pair with production paused, each under a systemd `EXIT` trap restoring production `:18091` and verifying `/health` (`status: ok`, `warming: false`) and M2 binary hashes (`8449496b…`):

| Window / Arm | Binaries / mode | Env / telemetry |
|---|---|---|
| **Win2 / `A_m1`** | Pre-M2 M1 rollback binaries (`2302399f…`), graphs on | `TF_DS_ZIP_CLOCKS=1`, `TF_DS_TIMELINE=1`, `TF_DS_ENGRAM_TRACE=1`, `TF_DS_PROMPT_READS=protected`, `QD=0` |
| **Win2 / `C_m2_aio_qd64`** | M2 binaries | `engram_aio=1` (`TF_DS_PF_ENGRAM_AIO=1`), `TF_DS_PROMPT_QD=64` |
| **Win2 / `D_m2_eager_coll`** | M2 binaries, **eager rounds** (`graphs=0`, required by `CollTimeNeedsEagerRounds`) | `TF_DS_COLL_TIME=1` (per-pass / per-round host collective call counts and times) |
| **Win3 / `M2_base`** | Promoted M2 production binaries (`8449496b…`) | `protected` reads, `QD=0`, `engram_aio=0` (production setting) |
| **Win3 / `M2_qd64`** | M2 binaries | `protected` reads, `QD=64` (buffered io_uring prompt ring) |
| **Win3 / `M2_base_reads`** | M2 binaries | `baseline` reads (no dedup), `QD=0` |
| **Win3 / `M2_base_reads_qd64`** | M2 binaries | `baseline` reads, `QD=64` |

**Prompt inputs:** token-ID prompts via `/v1/completions` (`prompt: [ids]`), max_tokens 4–8 for prefill timing and 256–3,200 for decode, generated from real text with the model's `tokenizer.json` using full word-level BPE pre-tokenization. For 64K runs, prompts came from a pool of **pairwise-disjoint 64K prompts** and every timed run had **`cached_tokens == 0`** (or automatic retry on an unused prompt). Cold prefill throughput is reported as `prompt_tokens / prefill_seconds` from server `tensorfold` metadata and cross-checked against `prompt_tokens / TTFT` (within ~0.5%).

**Phase clock (`TF_DS_ZIP_CLOCKS=1`) semantics (`zip_clock.zig`):** GPU events are recorded on the single model compute stream between enqueued operations. Since one stream serializes kernels and collectives, the intervals between consecutive events **partition the GPU's total stream execution time** — they sum to `prefill_s` on both ranks (`36.979 s` and `36.978 s` on the same run — cross-rank agreement to 1 ms!). There is no double counting. A gather's interval includes waiting on the wire for that collective.

**Kernel microbenchmarks (`moe-bench` on strix1 GPU, never on the pair):** standalone HIP programs loading the exact production kit `.hsaco` objects and our embedded `decode.hsaco`, allocating synthetic trellis layouts with exact dimensions/strides and realistic routing (`E=385` experts incl. shared, `slots=7`, `d=5120`, `i=1152`), verified to reproduce production's `moe_prod` time (`22.62 ms` microbench vs `23.04 ms` production per joint layer-chunk). Note strix1's HIP device reports `multiProcessorCount=20` (20 WGPs = 40 CUs — same gfx1151 WGP geometry as the pair).

---

## 3. Connected processes, threads and boundaries in prefill

```mermaid
flowchart LR
  C[LAN HTTP clients] -->|HTTP :18091| SRV
  subgraph S4[strix4 — rank 0]
    SRV[tensorfold-native HTTP threads]
    L0[lanes main scheduler thread\nprefillSlice / fillChunks / fillSplit]
    EH0[EngramHost epool\n64 regular + 63 prompt-only threads = 127 readers\n+ calling/ahead thread]
    RP0[rdma_proxy threads\nrocep101s0 100 Gb/s EDR RoCE]
    TC0[tcp_host sockets / peer link]
    KV0[KV compressed FP4 / FP8 pool + rings]
    SRV --> L0
    L0 --> EH0
    L0 --> RP0
    L0 --> TC0
  end
  subgraph S3[strix3 — rank 1]
    L1p[tf-dsv41-lanes peer loop\nframe recv fill_chunk / fill_pause]
    EH1[EngramHost epool\n64 regular + 63 prompt-only threads]
    RP1[rdma_proxy threads\nrocep101s0]
    TC1[tcp_host / peer link]
    KV1[KV pools / rings]
    L1p --> EH1
    L1p --> RP1
    L1p --> TC1
  end
  TC0 <-->|control frames fill_begin / fill_chunk / fill_pause\nand large non-RDMA transfers over TCP| TC1
  RP0 <-->|collectives: all_gather / exchange / prompt_gather\n(site prompt_engram / prompt_attn / prompt_moe)| RP1
  EH0 --> NVMe0[(strix4 NVMe Kingston QLC on LUKS\n~203 GB Engram weights+scales, scale range ~3.07 GB in page cache)]
  EH1 --> NVMe1[(strix3 NVMe Kingston QLC on LUKS\n~203 GB Engram weights+scales, scale range ~3.07 GB in page cache)]
```

### Measured process and memory facts

- **Thread counts:** `tensorfold-nati` on strix4 has **136 threads** (all named `tensorfold-nati`); `tf-dsv41-lanes` on strix3 has **131 threads**. 127 of those are the Engram `epool` workers (`model.zig:706-708`: `regular=64`, `extra=63` when `engram_aio=0`).
- **Virtual / resident memory:** `VmSize ≈ 120 GB` per process (GPU heap + mapped collective buffers); `VmRSS` of host pages is only **~2.1 GB (strix4) / ~3.0 GB (strix3)** (`RssAnon ~0.9 GB` on strix4) because the ~96 GiB of packed model weights per rank live in GPU memory (GTT/managed), not host anon RSS.
- **System RAM pressure:** `MemAvailable` is **~9.6–10.0 GB** and page cache (`Cached`) is **~7.5–10.4 GB** during prefill on both nodes. `MemoryMax=111G`, `MemorySwapMax=0`, GTT/HIP limit ~110 GiB. There is **not enough page cache to hold both the 6.14 GB of scale tables and any substantial weight working set** — weight reads must bypass page cache if scales are to stay warm.
- **Collective transport and topology:**
  - NIC is `rocep101s0` (Mellanox ConnectX-5 MT27800, 100 Gb/s 4X EDR RoCE v2), **PCIe link is Gen4 x4 (`16.0 GT/s x4`)** → PCIe ceiling **~7.9 GB/s** (~6.3–6.8 GB/s real RDMA payload limit on PCIe x4 before protocol overhead).
  - Live prompt-pass logs report collectives **all staged over `cable1`** (`collectives (stream idle): staged N, cable1 N, cable2 0, host 0`) — `cable2` carries **zero** and `host` (TCP fallback) carries **zero** in steady state. `TF_COLL_SLOTS=4` slots (`serve_lib.sh` / `pair.sh`).
  - Per target verify round on rank 0 (measured with `TF_DS_COLL_TIME=1`): **~83–94 `all_gather` host calls per round** (40 attention + 40 MoE + 2 Engram + aux). Total host API call time inside `all_gather` is tiny: **median 0.35 ms summed per round** (~2.5–4 µs/call — asynchronous submission). Real collective waits are paid on the stream/wire (`x_attn`, `x_moe`, `x_engram` phases or RDMA proxy event waits), not in host `all_gather` call CPU time.

---

## 4. Prefill ladder across reader modes (measured cold, `cached_tokens` verified)

All values are `prompt_tokens / prefill_seconds` tok/s: **median (min–max)**.

| Arm | 2K | 8K | 32K | 64K |
|---|---:|---:|---:|---:|
| **M1 baseline (`protected`, QD=0)** | 1,188 (1,150–1,305) | 1,515 (1,497–1,548) | 1,586 (1,583–1,598) | **1,587 (1,242–1,617)** |
| **M2 current prod (`protected`, QD=0)** | **1,357 (1,339–1,461)** | **1,763 (1,750–1,802)** | **1,812 (1,231–1,865)** | **1,654 (1,497–1,785)** |
| M2 `QD=64` buffered io_uring (`protected`) | 1,396 (1,195–1,432) | 1,628 (1,540–1,632) | 1,718 (1,695–1,721) | **1,486 (1,300–1,794)** |
| M2 `baseline` reads (no dedup), QD=0 | 1,456 (1,360–1,458) | 1,761 (1,760–1,787) | 1,770 (1,099–1,877) | 1,794 (1,543–1,851)* |
| **M2 `engram_aio=1` + QD=64** | **401 (217–461)** | **1,023 (710–1,176)** | **840 (810–1,282)** | **882 (842–900)** |
| **M2 `baseline` + QD=64** | **405 (365–974)** | **416 (389–454)** | 904 (673–1,706) | 1,746 (1,703–1,760)† |

\* `baseline` 64K median is from 3 non-contaminated runs (one of 4 runs had prefix overlap or higher variance; n=3 noted).
† Only n=3 cold runs at 64K; 2K/8K collapse to ~405 tok/s makes this mode unusable.

**Takeaways:**
- **`engram_aio=1` (kernel AIO on prompt reads) is a major prefill regression.** GPU-event `zip_clocks` on its 64K runs show `eg_rows` exploding to **44.2 s on rank 1** and `x_engram` to **43.1 s on rank 0** (total `77.8 s` per 64K prompt). Keep `engram_aio=0` for prompts (production setting).
- **Buffered `io_uring` (`QD=64`, `ring` path in `Pool.run`) is worse than the thread pool**, and catastrophic at 2K–8K when combined with `baseline` reads (~405 tok/s). `QD=0` buffered worker pool is the better of the buffered options, and O_DIRECT thread workers are better still (next section).
- `protected` vs `baseline` under buffered `pread` show small median differences within run-to-run Engram noise (`baseline` trimmed a few duplicate reads via dedup absence but suffered slightly more variance).

---

## 5. Exact 64K solo phase breakdown — fast vs slow (M2 production binaries)

Full GPU-event phase times in seconds for the four solo 64K runs (`rows=65536`, `chunks=32` of 2,048 rows, `fillSplit` zipped halves):

| Phase | Run1 r0 (36.98s) | Run1 r1 | Run3 r0 (43.76s) | Run3 r1 | Run4 r0 (36.70s) | Run4 r1 |
|---|---:|---:|---:|---:|---:|---:|
| `moe_prod` (joint MoE products) | 13.271 | 12.575 | 13.975 | 12.752 | 13.349 | 12.679 |
| `attn` (attention GEMMs + sparseAttn + norms + indexer) | 11.359 | 10.568 | 10.800 | 10.378 | 11.414 | 10.655 |
| `moe_whole` (early non-joint MoE + replay tail layers 20–39) | 2.444 | 2.289 | 2.432 | 2.284 | 2.496 | 2.297 |
| `route` (ffnMixes + router logits/topk) | 2.046 | 1.901 | 1.949 | 1.894 | 2.207 | 1.906 |
| `moe_down` (combine + shared down) | 1.729 | 1.715 | 1.754 | 1.717 | 1.762 | 1.716 |
| `mix_attn` (hcPre / hcPrePf stream mixes) | 1.700 | 1.626 | 1.670 | 1.623 | 1.721 | 1.630 |
| `moe_gate` (shared expert gate/up in overlap) | 1.240 | 1.146 | 1.156 | 1.130 | 1.239 | 1.155 |
| `x_engram` (Engram collective exchange / wire wait) | 1.018 | 0.179 | **0.443** | **7.217** | 0.283 | 0.187 |
| `eg_rows` (host row read join + upload + projection MM) | 0.582 | 1.531 | **7.909** | **0.946** | 0.574 | 0.743 |
| `eg_sum` | 0.525 | 0.512 | 0.547 | 0.511 | 0.555 | 0.512 |
| `x_moe` (MoE gather wire wait) | 0.442 | 1.477 | 0.463 | 2.189 | 0.415 | 1.741 |
| `eg_gate` | 0.288 | 0.284 | 0.286 | 0.285 | 0.288 | 0.284 |
| `mix_ffn` | 0.153 | 0.152 | 0.152 | 0.151 | 0.185 | 0.153 |
| `cut` (replayCut) | 0.097 | 0.095 | 0.095 | 0.094 | 0.097 | 0.096 |
| `x_attn` (attention gather wire wait) | 0.070 | 0.912 | 0.113 | 0.572 | 0.101 | 0.931 |
| `embed`, `head` | 0.016 | 0.016 | 0.016 | 0.016 | 0.017 | 0.016 |
| `gap` (slice pauses) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **Sum (= wall stream time)** | **36.979** | **36.978** | **43.759** | **43.759** | **36.702** | **36.702** |
| **Non-Engram subtotal** | **34.567** | **34.472** | **34.574** | **34.801** | **35.002** | **34.975** |
| **Engram subtotal** (`eg_rows+eg_sum+eg_gate+x_engram`) | **2.412** | **2.506** | **9.185** | **8.958** | **1.700** | **1.727** |

**What this proves:**
1. Every solo run takes **34.5–35.0 s of non-Engram GPU work**. GPU kernel compute variance between runs is **< 3%** (the apparent `moe_prod` ±0.6 s and `attn` ±0.6 s swings are overlapping queue/interval boundaries shifting adjacent phases slightly; their sum `moe_prod+attn` is `24.63 s` in run 1, `24.78 s` in run 3, `24.76 s` in run 4).
2. **100% of the 36.7 → 43.8 s solo regression is Engram** (`+7.47 s` Engram time on rank 0: `eg_rows` `0.58 → 7.91 s` and `eg_sum`/`x_engram` cross-rank coupling).
3. Notice the mirror symmetry: on the slow run **rank 0** spends `7.91 s` in `eg_rows` while **rank 1** spends `7.22 s` in `x_engram`. On other slow runs (`42.63 s`) rank 0 had `x_engram 6.54 s` on the peer and `eg_rows 7.29 s` on rank 0. Because both ranks must rendezvous at the Engram all-gather (`Zip.next` on `.prompt_engram`), whichever rank finishes its table reads later blocks the other rank's stream in `x_engram` (or the next `eg_sum`).

### Physical I/O measured during those exact runs (`prof_sampler.py`, `/proc/diskstats` + `/proc/pid/io`)

| Run (64K cold) | Node | Physical NVMe IOPS | Physical MB/s | Avg I/O latency (`ms_reading / reads`) | Disk util | Physical bytes read (process `read_bytes`) | Logical `pread` bytes (`rchar`) | `pread` syscalls/s | Total CPU cores used |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| #1 36.99s | strix4 | 23K | 187 MB/s | 1,275 µs | 100% | 6.91 GB | 0.34 GB | 68K | 2.1 |
| #1 36.99s | strix3 | 27K | 118 MB/s | 1,575 µs | 100% | 4.34 GB | 0.27 GB | 64K | 1.4 |
| #2 42.64s | strix4 | 18K | 130 MB/s | **4,196 µs** | 100% | 5.50 GB | 0.34 GB | 60K | 1.5 |
| #2 42.64s | strix3 | 23K | 101 MB/s | 1,572 µs | 100% | 4.34 GB | 0.27 GB | 56K | 1.3 |
| #3 43.77s | strix4 | 17K | 128 MB/s | **4,719 µs** | 100% | 5.35 GB | 0.34 GB | 58K | 1.4 |
| #3 43.77s | strix3 | 21K | 92 MB/s | 1,593 µs | 100% | 4.02 GB | 0.25 GB | 53K | 1.3 |
| #4 36.72s | strix4 | 21K | 167 MB/s | 1,364 µs | 100% | 6.05 GB | 0.33 GB | 68K | 2.1 |
| #4 36.72s | strix3 | 26K | 113 MB/s | 1,527 µs | 100% | 4.14 GB | 0.26 GB | 63K | 1.5 |

### Engram data-layout and cache arithmetic (root cause of slow runs)

- Engram table layout (`model-00047/00048-of-00048.safetensors` in `ds1214-engram`): **two tables (layers 1 and 14) of ~384M rows each**, weight row **256 B FP8** (`384M × 256 B ≈ 98.3 GB` per file) and scale row **8 B E8M0** (`384M × 8 B ≈ 3.07 GB` per layer, **6.14 GB total**). Both weight and scale tensors live inside the safetensors files, so `t.fd_w` and `t.fd_s` share page-cache accounting per inode.
- Hash geometry: `engram_max_ngram_size=4`, `engram_n_heads=8` → `(4−1)×8 = 24` hash heads total; each TP rank owns **12 hash heads** (`k = eh.hi − eh.lo = 12` columns). Per 2,048-token chunk per layer per rank, `n × k = 24,576` row lookups happen (`m = n*k`); projection weight `ew.k = 3,072 = 12 × 256`. At 64K tokens (32 chunks), that is **`1,572,864` weight-row lookups and `1,572,864` scale lookups per rank**.
- **Read amplification at 4 KiB page granularity:**
  - A random 256 B weight row sits in one 4 KiB page (16 possible rows/page; collision probability among 24,576 random lookups over 24.6M pages ≈ **0.3 collisions total** → virtually every lookup reads a distinct 4 KiB page). That is **16× read amplification** (`~6.3 GB` of physical pages per layer for only `~400 MB` of logical weights across the prompt, before dedup).
  - An 8 B scale row reads a 4 KiB page = **512× amplification** — *unless the scale page is already in page cache*.
- **Scale page residency (`warmScales`, `model.zig:760`):** startup warms each rank's **rank-local scale ranges** (`hasher.offsets[j][lo] .. offsets[j][hi-1]+prime[j][hi-1]`, ≈ half the table's row range = **~1.54 GB per layer × 2 = ~3.07 GB per node**). Those 3.07 GB fit comfortably in the ~8–10 GB of page cache **IF and only if weight reads do not displace them**.
  - **On rank 0 (`TF_DS_WEIGHT_CACHE` unset):** prompt weights use buffered `preadAll(t.fd_w, …)` with **no `fadvise`** and `Tables.open` never sets `POSIX_FADV_RANDOM`. So rank 0 streams hundreds of MB of cold weight pages per chunk straight through page cache, evicting the 3.07 GB of warmed scale pages and repeatedly forcing scale re-reads from QLC NVMe. Measured disk I/O size averaged **~8 KB per I/O** (`MB/s ÷ IOPS`), confirming kernel readahead (~`read_ahead_kb=128`) pulling extra sectors around random 4K misses.
  - **On rank 1 (`pair.sh:85` sets `TF_DS_WEIGHT_CACHE=buffered`):** `Tables.open` clones a private reflink inode (`prompt_fd` via `FICLONE`) and allocates **1 GiB** of `RowSet` software cache (`32 ways × 256 B`). Prompt weight reads go to `prompt_fd` and **`Pool.run` calls `fadvise(prompt_fd, 0, 0, DONTNEED)` after every chunk**. The 1 GiB `RowSet` holds < 0.6% of a 98 GiB weight table, so for scattered n-gram hashes its hit rate on unigrams/rare hashes is tiny; meanwhile buffered `pread` through the private inode still runs page-fault handling per 4K page before `DONTNEED` throws the pages away, and competes on NVMe with scale lookups.

### Standalone NVMe probe (read-only, 16 GiB span of Engram weight file, 4 KiB random `pread`):

| Threads / mode | strix4 random 4K IOPS (MB/s) | strix3 random 4K IOPS (MB/s) |
|---|---:|---:|
| 8 threads O_DIRECT | 54,470 (223 MB/s) | 47,998 (197 MB/s) |
| 32 threads O_DIRECT | **128,226 (525 MB/s)** | **65,382 (268 MB/s)** |
| 64 threads O_DIRECT | **159,399 (653 MB/s)** | **82,733 (339 MB/s)** |
| 32 threads buffered | 84,333 (345 MB/s) | 88,436 (362 MB/s) |

The QLC drives **can** serve random 4K pages at **65K–159K IOPS** with simple multi-threaded O_DIRECT, 3–6× higher than what live prefill extracts. Strix3's drive is also intrinsically ~1.9× slower on random O_DIRECT than strix4's drive (important because TP collectives make both ranks wait for the slower rank's Engram reads).

![MoE kernel breakdown and NVMe IOPS headroom](figures-2026-12-23/fig_pf_kernel_and_nvme_saturation.png)

---

## 6. Band saturations and kernel microbenchmarks against theoretical ceilings

### 6.1 Attention EXL3 linear GEMMs (`exl3.gemm` from kit, K2=10 i.e. 5.0 bpw, M2 production path `mmRows` → `exl3_prefill.matmul`)

Measured on strix1 gfx1151 GPU at `m = 1,024` rows (one zipped half-chunk, production `split_min=256` splits 2,048-row chunks into `s = 1,024` + `1,024`):

| Linear (local rank shape) | `rot_in` ms | `exl3.gemm` ms (bm=256) | Achieved TF/s | Tot ms per half | Per 2,048-token layer-chunk (×2 halves) |
|---|---:|---:|---:|---:|---:|
| `wq_a` (k=5120, n=1280) | 0.043 | 0.362 | 37.0 | 0.405 | 0.81 |
| `wkv` (k=5120, n=512) | 0.043 | 0.214 | 25.1 | 0.257 | 0.51 |
| `wq_b` (k=1280, n=16384) | 0.016 | 1.355 | 31.7 | 1.371 | 2.74 |
| `wo_a` (4 slices × k=4096, n=1024) | 4×0.036 | 4×0.296 | 29.1 (each) | 1.328 | 2.66 |
| `wo_a` hypothetical fused `n=4096` (k=4096) | 0.036 | 1.075 (bm=128) | 32.0 | 1.111 | 2.22 |
| `wo_b` (k=4096, n=5120) | 0.034 | 1.152 | 37.3 | 1.190 | 2.38 |
| **Sum with current separate `wo_a`** | | | | **4.557 ms** | **~9.11 ms** (+ `comp_wkv` on 4 source layers, indexer on 8 index layers) |

- Compare to measured `attn` phase: **11.36 s** on rank 0 over 20 layers × 32 chunks = **17.75 ms per layer per 2,048-token chunk**. Attention GEMMs account for **~9.1 ms (~51%)**; the remaining **~8.6 ms per layer-chunk (~5.5 s per 64K)** is `aux.sparse_attn`, indexer GEMM/scores/topk, `kvSourceUpdate`, RoPE, `kvNormRope`, `rmsnorm`.
- **Measured non-GEMM attention kernels:**
  - `aux.sparse_attn` (`tf_ds_aux_sparse_attn_h32_d512`, rows=1024, window=128, `n_idx=512` picks, flags=14 FP4 compressed final): **1.83 ms per call** → 2 calls per layer-chunk × 20 layers × 32 chunks = **~2.34 s per 64K**. Kernel occupancy is **only 1 block per WGP** because static LDS is **42,752 B** and registers are **215** (plus 12 B stack spills) despite `__attribute__((amdgpu_waves_per_eu(6)))` — LDS alone limits residency to 1 block/WGP (since 2×42.75 KB > 64 KB WGP LDS budget), i.e., **8 waves resident per WGP**.
  - `aux.hc_mix_pf` (mHC stream mix, rows=1024, world=2): **0.46 ms per call** — measured `mix_attn` total 1.70 s across ~1,280–1,600 calls + gather boundary ≈ ~1.3 ms/layer — matches kernel time plus queued gather overlap.
- **Why GEMM TF/s is ~30–37 TF/s:** gfx1151 FP16/BF16 WMMA peak is much higher, but `exl3.gemm` decodes **5.0 bpw trellis weights** (`k2=10`) inside the GEMM kernel — trellis bit-unpack + Hadamard (`H128`) arithmetic takes a large share of cycles per MAC, and `wkv` (`n=512` = only 4 strips of 128 columns → at `bm=256` grid is `4 × 4 = 16 blocks` on 20 WGPs = **80% of WGPs idle during `wkv`**). `wq_a` (`n=1280` → 10 strips × 4 = **40 blocks** = only 2 blocks/WGP).

### 6.2 MoE expert prefill kernels (exact layer geometry `d=5120`, `i=1152`, `E=385` incl. shared, `slots=7`)

Routing per 2,048-token layer-chunk: 6 random distinct routed experts per token in `0..383` plus shared expert slot at `e=384` (`p = 2,048 × 7 = 14,336` assignments; avg **32 rows/routed expert**).
Measured kernel times on strix1 gfx1151:

| Component | `r=2048, nm=64` (joint production shape) | Share | Physics / saturation |
|---|---:|---:|---|
| `count` (1 block, 1024 threads) | 0.016 ms | 0.1% | negligible |
| `place` (`native_pf_place`) | 0.034 ms | 0.2% | negligible |
| `rot` (`exl3.pf_experts.rot`) | **2.04 ms** | 9.0% | Reads `x` per assignment (`14,336` positions × 10 KB = 147 MB) and writes **two** fp16 rotated buffers `xg` + `xu` (`293 MB` written). Effective ~215 GB/s incl. L2 → bandwidth bound. A bit-exact vectorized rewrite (`native_pf_rot`, 8-byte vector loads/stores) measured **2.056 ms — 0 byte diffs but no speedup** (verified on strix1; reverted). |
| **`gu` (`native_pf_gate6` / kit `gu64_k6`)** | **12.25 ms** | **54.2%** | Reads ~1.70 GB of gate+up trellis weights (~139 GB/s HBM weight BW) and ~30–33 TF/s incl. 16-row tile padding. Registers 176, LDS 26.88 KB → **2 blocks/WGP (16 waves/WGP)**. |
| `down` (`down64_k6` / `native_pf_down5_64`) | **6.80 ms** | **30.1%** | Registers 188–189, LDS 28.99 KB → 2 blocks/WGP. |
| `combine` (`combine64`) | **1.47 ms** | 6.5% | Reads `p=14,336` fp32 `z` rows = **~293 MB** + writes 42 MB in 1.47 ms = **~228 GB/s — at LPDDR5X bandwidth roof** (peak ~256 GB/s). |
| **Total per joint layer-chunk** | **22.62 ms** | 100% | Matches production `moe_prod` (`13.27 s / 576` calls = `23.0 ms`) to within ~2%. |

`gu` flag probes on strix1 (same weights/picks): `PF_GA_GU=1` **16.94 ms (worse)**, `PF_KC=2` **13.20 ms (worse)**, `PF_RAWREG=0` **14.25 ms (worse)**, forced `__launch_bounds__(256, 3/4)` **12.29 ms (~unchanged)**. The existing `gu_body` is locally well-tuned for 32 rows/expert — incremental compiler-flag tuning will not unlock a 2× MoE jump.

Chunk/job size sweep (`nm` = rows/job max, `r` = tokens in chunk) measured on strix1:

| Configuration | Total MoE ms per chunk | **Normalized ms per 2,048 tokens** | Note |
|---|---:|---:|---|
| `r=1024, nm=64` | 16.39 ms | 32.78 ms | Splitting chunks hurts weight-decode amortization |
| `r=2048, nm=64` (current) | **22.62 ms** | **22.62 ms** | Reference |
| `r=4096, nm=64` | **40.59 ms** | **20.30 ms (−10.3%)** | `rot` grows to 4.47 ms; `gu` drops from 12.26 → 10.49 ms per 2,048 rows |
| `r=8192, nm=64` | 76.10 ms | 19.03 ms (−15.9%) | Requires larger collective/pool geometry; modest further gain |
| `r=2048, nm=128` | 28.05 ms | 28.05 ms (worse) | Over-padded jobs |
| `r=4096, nm=128` | 44.49 ms | 22.25 ms (worse) | Keep `nm=64` |

**Theoretical prefill roof for comparison:** on Strix Halo LPDDR5X (~256 GB/s peak, ~210–225 GB/s achievable), weight streaming is the fundamental MoE cost once all 384 experts are active. Per layer per rank all 384 experts × ~6.64 MB (K2=6; ~5.54 MB for K2=5 layers 18–25) ≈ **2.4–2.55 GB** of expert weights must be touched per chunk that activates every expert. For 20 layers over 32 chunks of 2,048 rows, minimum expert weight traffic is **~1.55 TB per rank** for layers `0..20` — at 200 GB/s that is **~7.8 s** of pure HBM traffic floor for `0..20` alone, plus trellis decode ALU. Realistically `moe_prod` + `moe_gate`/`down`/`route` at ~15–17 s total for all 40 layers is the achievable engineering target without changing quantization.

---

## 7. Decode domain — timings, latencies and connected processes

All decode runs below on loopback with `cached_tokens=0` for 2K contexts (64K-context decode used a cached 63,488-token prefix by design, noted).

| Scenario | Server decode throughput (`completion / decode_s`) | Wall throughput | SSE events & tokens/event | SSE inter-chunk p50 / p95 | Connected wait / phase behaviour |
|---|---:|---:|---|---|---|
| **C1 DSpark, 2K ctx** | **94.7 tok/s** (M2_base); 89.6–100.9 across arms | 69.8 tok/s (incl. TTFT) | ~72–89 events for 384 tokens (**~5.3 tok/event**) | **55.2 ms** / 86.6 ms (per SSE chunk = ~1 verify round emitting accepted burst) | Each DSpark round = target verify (up to `round_rows=16` width) + draft MTP pass; ~82–92 collectives per verify round over RoCE. Effective ~10.6 ms per committed token at 94.7 t/s. |
| **C1 non-draft (`draft:false`), 2K ctx** | **37.2 tok/s** (37.16–38.49) | 31.0 tok/s | 256 events / 256 tokens (**1.00 tok/event**) | **25.7 ms** / 43.5 ms (clean per-token ITL) | One target forward per token (~25.7 ms for 40 layers ≈ 0.64 ms/layer incl. KV, MoE and collective sync). |
| **C1 DSpark at 64K KV context** | **66.2 tok/s** (66.2–69.5; **−30% vs 2K**) | 48.8 tok/s | 89 events / 256 tok (~2.9 tok/event — acceptance drops at long context on this prompt type) | **41.2 ms** / 59.8 ms | Long-context sparse KV/indexer reads + lower draft acceptance (`2.88` tok/event vs `5.33` on 2K prompt!) — **acceptance length drop accounts for a large share of the 64K decode slowdown**, alongside KV bandwidth. |
| **C4 DSpark (4 concurrent streams)** | Sum of per-stream server `decode_s` throughput = **111.9 tok/s** | Wall aggregate (`total_tokens / wall_s`) = **63.1 tok/s** | Per-stream `dec_tps` `[23.3, 17.0, 33.5, 38.1]` tok/s | Per-stream ITL p50 ~99–112 ms | Draft model cost + wider target verify rows; high per-stream variance. |
| **C4 non-draft** | Sum server decode tps = **107.5 tok/s** | — | — | Per-stream ITL p50 **26–34 ms** | **DSpark at C4 gives only +4.1% aggregate throughput** (111.9 vs 107.5 tok/s) — speculative draft overhead nearly cancels its acceptance benefit once the target batch is already 4 streams wide. |
| **C1 eager + `TF_DS_COLL_TIME=1`** | DSpark 100.9 tok/s, non-draft 38.5 tok/s | — | — | ITL p50 54.3 ms / 25.9 ms | Host `all_gather` call overhead **0.35 ms/round total** — HIP graph launch savings are not the main decode lever here (eager rounds run within ~6% of graphed rounds). |

**Connected decode processes / threads:**
- On rank 0, the lane host scheduler thread drives `prefillSlice` vs `verify` rounds per budget; `rdma_proxy` worker threads service small collectives (`round_attn` 40 KiB? Actually `hidden=5120`, `slots` etc. — decode MoE/attention exchanges were logged at **40 KiB** frames) over RoCE, and Engram decode lookups (`round.zig:1358`) call **`eh.pool.gather` (buffered `pread` on `fd_w`/`fd_s` and `RowSet` if `buffered`)** — only ~12 lookups per layer per token on a rank, but they **share the page cache and pool threads with prefill** and run synchronously on the decode round critical path.
- Measured `rdma proxy` warnings in concurrency journals: a **256-byte `prompt_engram`** exchange stalled **3,350 ms**, and **40 KiB decode `round_attn` / `round_moe`** exchanges stalled **2,054–2,645 ms** waiting on peer arrival. Those are multi-second tail stalls, not bandwidth limits on a 40 KiB frame (40 KiB over 7 GB/s takes **5 µs** on the wire!). They occur when one rank is busy finishing a prompt slice or collective staging while the peer already entered its decode collective.

---

## 8. Concurrency — timings and mutual interference

Test: 2 concurrent decoding streams (2K prompts, 3,200 tokens target, `draft` serving default) run continuously while a **cold 64K prompt** is submitted into the pair. Compare cold 64K prefill solo vs during those 2 live decode streams:

| Metric | Solo cold 64K | 64K cold prefill with 2 decode streams live | Change |
|---|---:|---:|---:|
| Cold 64K `prefill_s` | **36.70–36.99 s** | **57.82–58.37 s** (both A_m1 and M2_base) | **+56% time** (throughput 1,772–1,786 → **1,123–1,133 tok/s**, **−36%**) |
| Zip `gap` phase (inter-chunk stream idle) | **0.00 s** | **20.65 s** (both ranks equal: 20.65 s r0, 20.65 s r1) | Host scheduler pauses prompt between slices |
| Non-Engram + non-gap compute | ~33.4 s | ~33.3 s | Unchanged per unit of GPU time |
| Concurrent decode stream `dec_tps` over whole 162 s window | ~94.7 tok/s (C1 solo) | ~19.9 tok/s per stream (`dec_s` server decode seconds basis) / `itl_p50` ~33 ms, `itl_p95` ~34 ms overall window | Decode streams still progress steadily (medians unaffected), but long-tail waits exist between slices and at RDMA exchanges |

**Why `gap` = 20.65 s appears during concurrency (exact code mechanism):**
- Production config sets `FILL_SLICE_MS=1000` (`serve-1214.conf`) and `pair.sh` sets `TF_FILL_SHARE=25`, `TF_FILL_CUT_IN=4096`, `TF_DS_FILL_SLICE_ROWS=1024`.
- `LaneHost.sliceNs` (`lane_host.zig:611`): returns `maxInt` when `activeCount() == 0` (solo prompt runs whole, `timed=false`, no per-chunk `stream.synchronize()` and no pause). When ≥1 stream is decoding, `sliceNs` returns **1,000 ms** (`budget_ns` finite → `timed=true` in `fillChunks`).
- In `fillChunks` (`lanes.zig:1339-1353`), after **every chunk** while `timed`, it runs **`m.stream.synchronize()`** (draining the GPU pipeline to measure elapsed GPU time!) and, once `m.now() - t0 >= budget_ns` (1 s), **pauses the prompt** (`send(.fill_pause)` to rank 1, `self.fill.paused = true`) and returns to the decode scheduler to run decode rounds. Those inter-slice decode rounds on the shared single GPU stream appear in `zip_clock` as **`gap` (inter-chunk idle)** — and they sum to **20.65 s** on the 64K prompt.
- Additionally, while concurrent decoders exist, `lanes.zig:1277` switches `fill.slice_rows` to `mixed_rows = TF_DS_FILL_SLICE_ROWS = 1024` (vs 2,048 solo), doubling frame/collective chunk count and reducing MoE weight-decode amortization (microbench at `r=1024` costs **16.39 ms/1024 rows = 32.8 ms per 2,048 rows vs 22.62 ms joint at 2,048 rows — 45% higher MoE cost per token!**).
  **This is a major hidden concurrency-prefill penalty:** `TF_DS_FILL_SLICE_ROWS=1024` cuts chunks from joint 2,048 rows to half-size chunks that cannot use the full 2,048-row joint `fillSplit` amortization (`splitAt(1024)` makes `s=512` per half — `512` rows per half chunk instead of `1024`), increasing per-token MoE trellis decode work substantially on top of the explicit time-share pause.

---

## 9. Ranked optimisation opportunities

Expected savings below are quantified against the **measured** baselines (34.5 s non-Engram compute floor, 1.7–9.2 s Engram variance, 20.7 s MoE share, 11.4 s attention share). Items marked **✓ started** are being implemented/tested in this pass.

### 9.1 Prefill optimisations (toward 2,400 tok/s at 64K)

| Priority | Opportunity | Mechanism & code locus | Expected effect (grounded) | Risk / verification |
|---|---|---|---|---|
| **P1 ✗ (tested & rejected on speed)** | Engram prompt weights via O_DIRECT, scales warm in page cache (`gatherPrompt`) | Implemented and A/B tested on loopback (see §11): read weights via O_DIRECT `fd_wd`, scales buffered, skipped `RowSet`/`prompt_fd`/`fadvise`. | **Measured regression, NOT promoted.** Forcing every weight row uncached to QLC NVMe lost page-cache weight hits and saturated the DRAM-less QLC controller with 127-thread wakes (`p50` gather 205 ms vs 136 ms buffered; rank-1 `p90` 1,544 ms vs 303 ms). Median 64K fell to **1,295 t/s** (`protected`) and **1,290 t/s** (`baseline`) vs window baselines of 1,832 / 1,784 t/s. Even with flag-wait (below) O_DIRECT median was **1,405 t/s** vs 1,815 t/s baseline. | Numerics were exact (**33/33 L1 hashes PASS** in window 1), unit tests `RC=0`. Reverted from default engine code (left only in branch history / test archive). |
| **P2** | **Re-align `TF_DS_FILL_SLICE_ROWS` for concurrent prefill (stop fragmenting 2,048-row chunks into 1,024)** | `lanes.zig:1277` `mixed_rows` when `nt != 0`. Test `TF_DS_FILL_SLICE_ROWS=0` (keeps full 2,048-row `fillSplit` joint chunks even when decode streams are live) or raise `slice_rows` allowed values to 2,048 (`pair.sh` case currently allows only `0|512|1024`, and `lanes.zig:915` only accepts `512` or `1024`!). | Microbench shows joint `r=2048` MoE costs 22.62 ms/2,048 rows vs 32.78 ms/2,048 rows when split to 1,024-row chunks — **up to ~35–45% less MoE work per token during concurrent prefill**, potentially cutting the concurrent 64K slowdown from +56% toward +25%. | L1 parity + concurrency ITL p50/p95/p99 check (larger frames mean coarser pause granularity, at most one 2,048-row chunk ~1.1s instead of ~0.55s before checking budget). |
| **P3** | **Remove per-chunk `m.stream.synchronize()` in timed slices (`lanes.zig:1342`)** | In `fillChunks`, every chunk calls `m.stream.synchronize()` to test elapsed budget, draining the GPU queue and preventing the host from queuing the next chunk's Engram upload/kernels while current chunk finishes. | Removes pipeline-drain bubbles per chunk under C2/C4 prefill (each drain costs GPU tail/launch bubble; also lets Engram `ahead` thread's next reads overlap GPU execution instead of starting after a drain). Use `gpu.Event` recorded per chunk + non-blocking query after checking wall/GPU elapsed every 2–4 chunks, or sync once at slice end. | Medium-low: must still obey slice budget within ~1 chunk tolerance and keep rank 0 / rank 1 frame order identical. Gate: concurrency cold 64K `gap` time and L1 token hashes. |
| **P4 ✗ (tested per-layer flag wait — neutral/slower)** | Engram per-layer `ahead_ready` atomic flag wait instead of thread join at layer 0 | Tested on loopback (`bin-pfb2k`): made `ahead_ready` atomic release/acquire and in `fillSplit` `EarlyEngram.rows` waited on layer `l`'s flag only (joining thread only after layer-14 rows ready or when not covered). Reduced `eg_rows` on rank 0 from 7.9 s → **0.58 s**, but rank 1's `eg_rows` stayed **12.5 s** and its stall moved to rank 0's `x_engram` (**11.7–12.0 s**) because strix3's QLC disk gathers themselves still take ~0.26 s (p50) and up to 1.5 s (p90). | Buffered + flag-wait cold 64K median **1,771 t/s** vs same-window M2 baseline **1,815 t/s** — slightly slower within noise. Concurrency identical (**1,369 vs 1,367 t/s**). Rejected/reverted. | Showed that thread-join blocking was *not* the root bottleneck; raw QLC gather throughput on misses is. |
| **P5** | **`sparseAttn` LDS reduction to get 2 blocks/WGP instead of 1** | `aux_attn.hip` (in repo) compiles with **42,752 B LDS + 215 regs → 1 block/WGP (8 waves/WGP)** measured, and takes **1.83 ms per 1024-row call** (**~2.34 s per 64K** in layers 0–20). Static LDS arrays `kc[CH][HD+8]`, `kt[HD][CH]`, `pc[H][CH]` scale with `CH` (chunk of keys): halving `CH` or staging `pc` scores through registers/recompute (or splitting heads 32→16 per block) cuts LDS below 32 KB. | With 2 blocks/WGP (16 waves/WGP) memory latency hiding doubles on sparse KV gathers → expect **~1.83 → ~1.0–1.2 ms** → **~0.9–1.3 s saved per 64K prefill**. Note `aux.sparse_attn` is currently bound from kit (`m.aux = hip_load.aux`), so our own `aux_attn` override must be compiled into embedded `decode.hsaco` and bound via `loom.*` ID (same pattern as M2 `dense_f16_mm` — proven workflow). | Exact math reordering risk: LDS tile size changes reduction grouping slightly in floating point → verify L1 33/33 token hashes and `draft:true` vs `draft:false` parity; if hashes shift, keep behind opt-in flag or verify exact summation order. |
| **P6** | **Larger joint prefill chunk (`chunk_rows` 2048 → 4096 with `nm=64`)** | Microbench `r=4096, nm=64` = 40.59 ms per 4096 rows = **20.30 ms per 2,048 rows vs 22.62 ms** (`gu` drops 12.26 → 10.49 ms per 2K). In `model.zig` `chunk_rows = 2*coll.rank_rows` and `Chunk.initSplit` zero-copy `mapped_rows` path requires `cap == rank_rows` (`cap = chunk_rows/2`) — so `chunk_rows=4096` needs `coll.rank_rows=2048` (`rank_bytes` doubles, mapped collective region grows by 2×) plus `lanes.zig` `pool`/`growth_rows` math checks. | **~10% less MoE product time** → roughly **−1.3 s** on 64K prefill. | Chunk `rows` changes GEMM shapes (`m=2048` vs `1024` per half) and KV compressor group boundaries (`compress_ratios` group alignment at multiples of 4 — 2048 and 4096 are multiples of 4 and 128 so compressor state stays aligned), still verify L1 33/33 token hashes before adopting! |
| **P7** | **Fuse `wq_a` + `wkv` input rotation and run `wo_a` groups concurrently / batched** | Attention `mmRows` runs `wq_a` then `wkv` sequentially with two `rotIn` passes over `x`; runs 4 `wo_a` slices as 4 sequential GEMMs on 32–40 blocks each. A single concat-N GEMM (`wq_a`+`wkv` strips contiguous: `n = 1280+512 = 1792` per half, 14 strips) or launching independent linears on 2 HIP streams lets `wkv` (`16` blocks at bm=256) overlap `wq_a`'s tail. | Attention GEMM sum is ~9.1 ms/layer-chunk; fusing `wq_a`+`wkv` and overlapping `wo_a` can save ~1.5–2.5 ms per layer-chunk → **~1.0–1.6 s per 64K**. | Requires packing two Linear strip tables into one adjacent weight buffer at load (or custom concatenated `exl3.gemm` descriptor table). Verify L1 hashes (GEMM per-row bits unchanged if strip layout identical and same `bm`). |
| **P8** | **MoE `gu` LDS double-buffer A pipeline (kernel code change in `exl3_pf.hip` / `prefill.hip`)** | `gu` is 12.25 ms/layer (13.25 s/64K); `kloop3` calls **two block-wide `lds_barrier()` per 4 k-tiles** (`80` barriers/block over `KT=320`). Double-buffering the A activation chunk in LDS with **one barrier per 4–8 k-tiles** eliminates cross-wave stalls between `as` reads and `A.store`. | Untested prototype target: cutting barrier stalls by ~30–50% could shave **1–2 ms off `gu`** → **~0.6–1.2 s per 64K**. Microbench-first on strix1 (fast, zero pair risk), only wire in if clean win and bit-exact K-order WMMA accumulation preserved. | Keep exact k-tile accumulation order and `-ffp-contract=off` flags so FP32 sums are bit-identical. |
| **P9 (Not recommended / rejected by measurement)** | `engram_aio=1` for prompts; `QD=64` buffered `io_uring` prompt ring; `nm=128` MoE jobs; `TF_DS_PF_NM` override; `native_pf_rot` store vectorization alone | All measured directly on loopback or strix1 GPU above. | **Negative or ~0% gains.** | Avoid spending implementation time on these. |

### 9.2 Decode optimisations

| Priority | Opportunity | Evidence & expected effect |
|---|---|---|
| **D1** | **Bypass or narrow DSpark when 3–4 streams are active (`draft_bypass_at`)** | `config.zig:55` `draft_bypass_at` defaults to **0 (off)**; `engine.zig:305,345` already supports skipping draft budgets when active streams ≥ threshold! Measured C4 aggregate server decode throughput: **DSpark 111.9 tok/s vs non-draft 107.5 tok/s (+4%)**, while C4 non-draft per-stream ITL p50 is **26–34 ms** vs DSpark **99–112 ms** (SSE chunk basis). Setting `draft_bypass_at=3` (or 4) removes draft compute and tree-verify width at C4, freeing GPU capacity for concurrent prefill and reducing latency jitter — expected **+4–12% C4 aggregate and much lower ITL variance**. Gate: C4 tok/s and L1/batch golden check (target output unchanged because target verify always decides tokens even with draft — lossless). |
| **D2** | **Non-draft batch-1 decode is at ~85 GB/s HBM effective — 2× below memory roof** | C1 `draft:false` = 37.2 tok/s (`25.7 ms/token` for 40 layers ≈ 0.64 ms/layer). Per-token active expert weights per rank (`6` routed + `1` shared ≈ 7 × ~4.4 MB gate/up + down) ≈ **~40–45 MB per layer** → 40 layers ≈ **1.6–1.8 GB** per token per rank + attention ~0.3–0.5 GB = **~2.1 GB/token**. At 25.7 ms/token that is **~82 GB/s** vs ~200+ GB/s achievable. Kernel fusion / fewer collectives per layer (82–92 collective launches per token!) or fewer decode-layer kernel launches would cut per-layer overhead. Note decode `TP2` does **2 all-gathers per layer** across PCIe-x4 NIC — reducing collective count via fused MoE reduce or wider per-collective packing is the classic TP2 decode lever. |
| **D3** | **Engram decode `pread` locality / scale-cache protection** | Decode Engram (`round.zig:1358`) uses buffered `pool.gather` (shares page cache with prompt reads and `RowSet`). Prompt O_DIRECT weights were tested and rejected (slower); protecting decode scale cache without O_DIRECT requires trimming readahead pollution and prompt weight page-cache footprint, or using small-bounce unbuffered only for large uncached prompt bursts at bounded QD (≤32) if revisited. |
| **D4** | **64K context decode acceptance drop (`2.88` tok/event at 64K vs `5.33` at 2K)** | Part of the 94.7 → 66.2 tok/s drop at 64K is lower DSpark acceptance on the specific long-context workload (and context-length KV/indexer reads). Investigate `index_topk` / DSpark draft context representation at long context (`draft.zig` taps vs compressed KV) and adaptive draft tree depth at 64K+ (smaller tree when acceptance drops saves verify compute). |

### 9.3 Concurrency optimisations

| Priority | Opportunity | Evidence & expected effect |
|---|---|---|
| **C1** | **Combined P2 + P3 for prefill-under-decode (slice rows + remove per-chunk sync)** | Biggest lever on the measured **+56% cold-prefill time** under concurrency: full 2,048-row joint chunks avoid the +45% MoE cost per token from `slice_rows=1024`, and removing per-chunk `stream.synchronize()` stops pipeline drains. Target: concurrent 64K prefill from 57.8 s down toward **~42–45 s** while keeping decode median ITL near current levels. |
| **C2** | **Protect short interactive prompts from cold 64K prefill (`FILL_CUT_IN` / `FILL_SLICE_MS` tuning)** | Production `pair.sh` sets `TF_FILL_CUT_IN=4096` (prompts < 4K can cut in at slice boundaries) and `FILL_SLICE_MS=1000` (`serve-1214.conf`), `TF_FILL_SHARE=25` (decoders owed `took*25/75 = 33%` of prefill slice time via `owe()`). On a TP pair with 100 GbE, **shorter prefill slices (`FILL_SLICE_MS` ~300–500 ms)** allow short prompts and decode rounds to cut in faster without lengthening slices — must be balanced against the overhead of pausing/resuming (`fill_pause` frames + `stream.synchronize()`). Sweep `FILL_SLICE_MS` (250, 500, 1000 ms) and `TF_FILL_SHARE` (20, 35, 50%) on C2/C4 workloads measuring p50/p95 TTFT of short prompts alongside long-prefill completion and decode ITL. |
| **C3** | **Eliminate multi-second RDMA proxy exchange stalls during concurrency** | Observed 2.05–3.35 s stalls on 40 KiB decode and 256 B `prompt_engram` RDMA-proxy exchanges. All collectives stage over `cable1` (`cable2=0`, `host=0`) — one NIC port shared for everything on PCIe Gen4 x4. Inspect `rdma_proxy` slot occupancy / `TF_COLL_SLOTS=4` queueing when long prompt `prompt_gather` transfers (tens of MB each) share the 4 RDMA slots with small decode exchanges. Separating small decode collectives from bulk prompt gather slots (or raising slots / prioritizing decode-sized exchanges in `rdma_proxy`) directly attacks those multi-second tail latencies. |

### 9.4 What a realistic path to 2,400 tok/s at 64K looks like (updated with measured outcomes)

First-wave host/overlap tweaks were measured and **did not beat the 36 s class baseline** (full results in §11). In particular O_DIRECT weight reads lost to buffered `pread` on this QLC flash, and per-layer read-ahead flag waits only shifted the wait between ranks. The GPU compute floor itself is **~34.5 s** (best observed single prefill runs **34.89–35.3 s = 1,856–1,878 tok/s**, with individual prompts warming into page cache).

That means bridging to **2,400 tok/s (27.31 s)** must cut **~7.2 s of real GPU kernel time** off a clean ~34.5 s baseline run (host tweaks alone cannot cross 34.5 s). Realistic staged kernel roadmap to test (each on strix1 GPU microbenchmark first, then loopback A/B with L1 hash and draft/no-draft parity gates):

| Stage | What must be built & verified | Expected solo 64K time | Expected tok/s |
|---|---|---:|---:|
| Current promoted M2 clean runs (typical 4/5 fast runs) | As shipped | 35.3–36.1 s (fast); window medians 36.1–36.7 s, worst-window median 39.8 s | 1,780–1,856 typical (1,650–1,830 window medians) |
| **Milestone A (~2,000–2,050 t/s): P5 `sparseAttn` 2 blocks/WGP + P7 attention GEMM fusion/overlap** | `sparseAttn` LDS < 32 KB (2 blocks/WGP) saves est. ~0.9–1.3 s; fused `wq_a`+`wkv` and packed `wo_a` GEMM ~1.0–1.6 s; plus removing per-chunk `stream.synchronize()` in timed slices | **~31.8–32.5 s** | **~2,010–2,060** |
| **Milestone B (~2,200–2,300 t/s): MoE weight-decode amortization** | `chunk_rows=4096` with `nm` pinned to **64** (note stock `pfPlan` auto-picks `nm=128` at r=4096, which benchmarked slower — must pin 64!) giving −10% `gu` (~−1.3 s), plus a real `gu` ALU/LDS pipeline improvement beyond flag tweaks (target `gu` 12.25 → ~9.5 ms per layer → ~−2.0 s across 20 layers) | **~28.5–29.5 s** | **~2,220–2,300** |
| **2,400 t/s target (≤ 27.31 s)** | Further MoE trellis decode throughput (~`gu`+`down` from 19.05 ms to ~15–16 ms per joint layer) and/or cross-prompt grouped expert batching so each expert's trellis weights decode once for ≥64–128 rows even when combining concurrent prompts | **≤ 27.3 s** | **≥ 2,400** |

Honest bottom line after this pass: **the remaining prefill deficit is now squarely a GPU-kernel efficiency problem (~34.5 s compute floor vs 27.3 s target), not just Engram cache tuning.** Engram I/O still causes intermittent +6–10 s outliers (~1,200–1,500 t/s runs) that host-side cache tweaks so far only partially tamed; addressing those requires either bounded-QD background reads that fit inside overlap without page-cache churn or a small (a few GB) pinned hot-row buffer for Engram's most frequent n-gram hash buckets (n-gram hash skew is real — `protected` dedup saw 18–20% duplicate row IDs per gather on rank 0, suggesting hot buckets).

> **Update (2026-12-23 — measured results in §12):** the P5 (`sparseAttn` LDS occupancy) and P6 (`chunk_rows=4096` with `nm=64` pinned) rows in this table and §9.1 have now been implemented and A/B tested on loopback. **Neither delivered:** P6 regressed cold 64K to 1,157 t/s median (and decode ITL p95 to 8,663 ms under concurrency); P5 was bit-exact but only ~1–4% faster in kernel microbench and within noise end-to-end. Neither was promoted. The projections above for Milestone A/B from those two knobs are superseded by §12.

---

## 10. Prefill fix candidates implemented and tested (final record)

Four candidate directions were implemented, built on strix1 CPU (never on the pair GPUs), unit-tested, and A/B tested on loopback with production auto-restored after each window:

1. **`P1` Engram prompt O_DIRECT weights** (`bin-pfa2k`, SHAs `c167af13…` / `07a2d9dd…`):
   - `engram_io.zig`: added `Pool.gatherPrompt` reading weight rows through O_DIRECT `fd_wd` (`readDirect` 4 KiB-aligned bounce read + exact 256 B row copy) and scale rows via buffered `pread` on `fd_s`; skipped 1 GiB `RowSet` allocation, reflink `prompt_fd` clone, and per-chunk `fadvise(DONTNEED)`; skipped buffered `io_uring` ring path for these gathers. `prompt.zig` prompt read sites called `gatherPrompt` (decode `round.zig` path untouched).
   - Unit tests: **`test-dsv41-hip-host` RC=0**. L1 parity in window 1: **33/33 PASS** (numerics bit-exact). Speed: regressed heavily (§11).
2. **`P4` per-layer read-ahead atomic flag wait** (`bin-pfb2k` alone and combined with `P1`):
   - `ahead_ready` converted to `std.atomic.Value(bool)` with `.release`/`.acquire` semantics, error paths store flags so waiters never hang, and `EarlyEngram.rows` waited on layer `l`'s flag only (joined thread after layer-14 rows ready) instead of joining the whole `ahead` thread at layer 1.
   - Unit tests: **`RC=0`** on `pfb2k` (`cc7c65a1…` / `75b3ce23…`). Speed: no solo gain (§11).
3. **`P1+P4` combined** (also in `bin-pfb2k` with `wdirect=1`): O_DIRECT weights + per-layer flag wait. Unit tests `RC=0`. Cold 64K median 1,405 t/s vs 1,815 t/s baseline — rejected.
4. **`PFC` MoE joint-all shared expert (`overlapJobs` disabled in `fillSplit`)** (`bin-pfc`, SHAs `911c8bf8…` / `4a11bcda…`):
   - One `promptProducts` call over all `E=385` experts (including shared expert slot) instead of separate `SharedJobs` overlap `jobs.gate`/`jobs.down` micro-launches.
   - Unit tests: **`RC=0`**. L1 parity: **33/33 PASS**. Cold 64K median **1,725 t/s** vs same-window baseline **1,784 t/s** — slower; rejected and reverted to stock `overlapJobs` in the branch.
5. **Config-only arm `M2_r1plainwc`** (M2 production binaries, rank 1 `TF_DS_WEIGHT_CACHE` left unset instead of `buffered` via wrapper): removed rank 1's 1 GiB `RowSet`/`prompt_fd`/`fadvise` so both ranks used plain buffered `pread`. L1 parity **33/33 PASS**. Solo 64K median **1,789 t/s** vs same-window baseline **1,784 t/s** (flat), **but concurrency cold 64K regressed from 1,380 t/s to 1,209 t/s and decode SSE ITL p95 jumped from 1,221 ms to 3,239 ms** — rejected on concurrency tails.

### Final code disposition

All rejected prototype changes (O_DIRECT prompt weights, atomic `ahead_ready` flag-wait, MoE `overlap=null` override, `chunk_rows=4096` geometry) were **reverted out of default engine code**: `host/` on the tip of branch `agent/ds41-18091-prefill-opt` is **byte-for-byte identical to `6950db8`** (promoted M2 `chunk_rows=2048` / `rank_rows=1024` plus the previously user-approved L3/L4 `wide_t1` server decoupling; verified `git diff 6950db8 -- host/` empty). The branch retains: the full profiling report and figures, raw loopback A/B JSONs/logs and chart/window scripts (`deploy-18091/prefill-prof-20261223/`), and the profiling/A/B harness in `tools-m1/`. Bulky gzipped full unit journals and per-phase sampler traces are also archived on strix1 at `/home/cylon_halo1_ai/AI-Takeover_NC/strix1/DS41/DS41_1214/prefill-prof-20261223/`. Production `:18091` was **never overwritten** — it still runs promoted M2 binaries (`8449496b…` / `e9c53358…`) throughout.

---

## 11. Complete loopback A/B results for prefill fixes

### Solo cold 64K prefill (`prompt_tokens / prefill_s` from server metadata, `cached_tokens < 64` on every included run — actual `0` on listed runs)

| Candidate arm | Window baseline in same test | Candidate median tok/s (median s) | Candidate range tok/s (min–max) | n | L1 33-probe hash parity | Verdict |
|---|---|---:|---|---:|---|---|
| M2 production (prof2 window) | (M1 in window 1,587 t/s med) | 1,654 t/s (39.82 s) | 1,497–1,785 | 4 | baseline | Baseline reference (2 slow runs included) |
| **O_DIRECT `protected`** (`bin-pfa2k`) | M2 in pfix1: **1,832 t/s (35.77 s)** (range 1,257–1,856, n=6) | **1,295 t/s (50.59 s)** | 967–1,752 | 6 | **33/33 PASS** | **Rejected (−29% vs baseline)** |
| **O_DIRECT `baseline`** (`bin-pfa2k`) | (same pfix1 M2 baseline) | **1,290 t/s (50.79 s)** | 684–1,636 | 6 | (not run separately) | **Rejected** |
| **O_DIRECT + per-layer flag wait** (`bin-pfb2k`) | M2 in pfix2: **1,815 t/s (36.10 s)** (range 1,579–1,826, n=5) | **1,405 t/s (46.64 s)** | 1,381–1,847 | 6 | **Incomplete — see crash note below** | **Rejected** |
| **Buffered + per-layer flag wait** (`bin-pfb2k`, wdirect off) | (same pfix2 M2 baseline 1,815 t/s) | **1,771 t/s (37.01 s)** | 1,479–1,840 | 6 | (same flag code as O_DIRECT+flagwait) | Neutral/slightly slower — not promoted |
| **MoE joint-all (`PFC`)** (`bin-pfc`) | M2 in pfc window: **1,784 t/s (36.74 s)** (range 1,772–1,817, n=4 — tightest baseline) | **1,725 t/s (38.00 s)** | 1,215–1,743 | 6 | **33/33 PASS** | **Rejected** |
| **Rank-1 plain weight cache (config only)** | (same pfc window baseline 1,784 t/s) | **1,789 t/s (36.64 s)** | 1,357–1,821 | 6 | **33/33 PASS** | Solo flat; rejected on concurrency (below) |

**Crash / incident notes recorded honestly:**
- Window 1 O_DIRECT arm passed 33/33 L1 hashes cleanly.
- In window 2, during `PFB_wdirect_prot` L1 probe requests (12 probes had matched `True` before failure), rank 0 `tensorfold-native` **segfaulted inside upstream `statusFn` (`lane_host.zig:304`: `total += job.request.prompt.len` while iterating `h.admitted.items`)** called from `engine_api.zig:255 status` / `server/routes.zig:20 dispatch` on an HTTP status request. Subsequent HTTP requests hit `ConnectionRefusedError`. This frame (`lane_host.zig` / `statusFn`) was not touched by any of our Engram changes; it is a race between the HTTP status polling thread and job lifetime on completion. Remaining arms still stopped cleanly and production restored healthy on M2 after every window. Note for follow-up: `lane_host.zig:303-304` status iteration over `job.request.prompt` under `h.mutex` is a latent upstream crash site worth hardening separately.
- One cosmetic script log line (`journalctl ... > "$OUT/${tag}_journal.jsonl"`) failed in window 3 with a path redirection error after arms finished; all measurement JSON files (`*_cold.json`, `*_conc.json`, `*_l1_parity.log`) and unit journals on strix4 were unaffected and preserved.

### Concurrency cold 64K (2 decoding streams live during one cold 64K prompt, `conc_one.py`, `cached_tokens=0` on the 64K prompt)

| Arm | Cold 64K prefill tok/s during concurrency (time s) | Decode SSE chunk ITL during prefill (p50 / p95 median across 2 streams) | Verdict |
|---|---:|---:|---|
| `M2_base` (`pfix2` M2_conc_base) | **1,367 t/s (47.94 s)** | 64 ms / **1,197 ms** | Baseline |
| `M2_base` (`pfc` window M2_base_c) | **1,380 t/s (47.49 s)** | 64 ms / **1,221 ms** | Baseline (highly reproducible ~47.5–47.9 s) |
| Buffered + flag-wait (`PFB_buf_prot`) | **1,369 t/s (47.86 s)** | 64 ms / **1,215 ms** | Unchanged |
| MoE joint-all (`PFC_joint_all`) | **1,335 t/s (49.11 s)** | 64 ms / **1,253 ms** | Slightly worse |
| Rank-1 plain weight cache (`M2_r1plainwc`) | **1,209 t/s (54.21 s)** | 85 ms / **3,239 ms** | **Bad concurrency regression** |

![Prefill fix A/B results](figures-2026-12-23/fig_pf_fix_ab_results.png)

**Summary of this fix pass:** production remains cleanly on promoted M2 (no regression installed, no binary promoted). We proved on measured data that (a) prompt O_DIRECT weights and rank-1 weight-cache removal are counterproductive on this QLC NVMe under concurrency, (b) read-ahead thread-join latency is a symptom rather than root cause, (c) `SharedJobs` overlap scheduling already earns its complexity, and (d) with non-Engram GPU compute constant at ~34.5 s, breaking through ~1,880 tok/s toward 2,400 tok/s requires the kernel-level changes in MoE trellis decode and attention EXL3 GEMM fusion/throughput (P5 `sparse_attn` occupancy and P6 chunk size have since been tested in §12 and did not deliver — see §12.5).

---

## 12. P6 (`chunk_rows=4096`, `nm=64`) and P5 (LDS-union `sparseAttn`) — strix1 microbenchmarks and loopback A/B (2026-12-23)

Both were implemented, microbenchmarked on strix1's GPU (`gfx1151`) first, unit-tested on strix1 CPU (`test-dsv41-hip-host` **RC=0**), and then A/B tested on loopback (`strix4:18143` + `strix3`) in a single clean window (`p65win-20261223T085717Z`). **Neither was promoted.** Production `:18091` stayed on promoted M2 (`tensorfold-native 8449496b…`, `tf-dsv41-lanes e9c53358…`) and was verified healthy (`status: ok`, `warming: false`, hashes re-verified after window restore).

### 12.1 Code and isolation

- Candidate code is preserved on branch **`agent/ds41-18091-p65-lab`**, commit **`ffdfc69101d0f592f70da5f03e1043b4126b2cf8`**, pushed and verified with identical SHA on **GitLab** and **GitHub** (local branch `p65-lab` in worktree `/home/cylon_halo1_ai/loom/worktrees/p65`). It is explicitly a non-promoted lab branch. The report branch `agent/ds41-18091-prefill-opt` keeps stock promoted M2 `host/` source unchanged.
- **P6 candidate binaries** (`tensorfold-native 6180e87b…`, `tf-dsv41-lanes a4211da1…`, ReleaseSafe):
  - `coll.rank_rows = 2048` (`rank_bytes` = 40 MiB), `model.chunk_rows = 2 * coll.Coll.rank_rows = 4096` (`65536`-token prompt → **16 full 4,096-row chunks**, split into two 2,048-row halves by `splitAt`; `cap == rank_rows` so zero-copy mapped gathers in `Chunk.initSplit` stay enabled).
  - P6 arms ran with `COLL_SLOT_KIB=45056` (`45,056 KiB` slots) so `slot_bytes >= wireLen(rank_bytes)` and `direct_rows=1` direct mapped RDMA staging stays active (journal confirmed `slots of 45056 KiB`).
  - `pfPlan` `nm` pinned to **64** (`plan.nm = 0`, `maxjobs = p/64 + 385`), which also keeps `exl3_experts.overlapJobs` `SharedJobs` overlap enabled (it returns `null` for `nm=128`).
  - **Critical correctness discovery (`native_pf_place` ballot limit):** stock `native_pf_place` in `kernels/prefill.hip` packs hit ballots into a single `uint64_t hits` with `groups = (limit+255)/256` — sized for **`limit <= 16,384` picks**. At `r_joint = 4096` (`p = r_joint * 7 = 28,672` picks) `groups = 113`, so `1 << j` for `j >= 64` overflows the 64-bit shift and would silently corrupt expert routing if one only raised `promptProducts`'s `16,384` native guard. We extended `native_pf_place` to use two scalar `uint64_t` masks (`hits0`, `hits1` — no stack arrays) supporting `limit <= 32,768`, and raised the `promptProducts` native guard to `<= 32,768` (keeping `nm == 0` `d/i` shape checks).
  - Verified on strix1 GPU: full `count → place_w → rot → native gate → down → combine` output is **bit-exact (`relL2 = 0`, `maxdiff = 0`)** against `kit place → rot → kit gu64 → kit down → combine` on random routing with non-zero weights at `r = 100, 2048, 3000 and 4096` (and `native_pf_place_w` itself is 3× faster than kit `place`: 0.06 ms vs 0.19 ms at `r=4096`).
  - Note: a `03:45` test of `bin-pf4k2` earlier that day had logged `zip_clocks` `"rows": 2048` — its binary had `model.chunk_rows=2048` with mismatched `rank_rows`/`SLOT_KIB`, so that run never tested real 4,096-row chunks. This §12 run is the first clean `chunk_rows=4096` test.
- **P5 candidate kernel (`aux.sparse_attn` LDS union):**
  - `aux_attn.hip`: `kc[16][520]` (16,640 B) and `kt[512][16]` (16,384 B) overlap in a `union` — they are never read simultaneously. Per chunk: read transpose source into registers + compute `S` WMMA partials and store `sp` → `lds_sync` → write `kt` from registers into the union storage + run exact softmax → `lds_sync` → exact PV WMMA → `lds_sync` → `stage(it+1)` next keys into `kc` → `lds_sync`. WMMA inputs and softmax reduction order are unchanged.
  - Static LDS **42,752 → 26,368 B**, occupancy **1 → 2 blocks/WGP** (8 → 16 waves/WGP), VGPRs `215 → 237`, local memory `12 B` unchanged.
  - Verified **bit-exact (`mismatches = 0`)** on all 10 test shapes (prompt FP4/bf16/ring/window-only/333-row partial tail with invalid `-1` picks, and decode `sp=8` `pm`/`pl`/`po` partial buffers byte-identical), including testing the **exact shipped `.hsaco` object** (`0e645406…`) loaded via `hipModuleLoad` against stock kit object `ab07cbdc…`.
  - Loopback deployment used a **surgical overlay on a copy of stock kit** (`/var/tmp/dsv41-p65-kit` on both strix4 and strix3, not touched in production `$KIT`): only the `aux.sparse_attn` kernel entry's `object` (plus `lds_static=26368`, `vgpr=237`) changed and the new object added; all 316 stock kernel entries (including all `tri.*` Triton kernels) and `args`/`kernarg_size`/`block` ABI preserved. Manifest SHA-256 `7d791619b30f9376eef5050b3ebbc7b5ad51408e393c245fa5c11bd4190ba1e6` on both hosts.

### 12.2 Strix1 microbenchmark results

**P6 MoE expert products (r_joint = 4096 tokens across the two halves vs 2 × r_joint = 2048 production calls, kit + embedded decode.hsaco kernels on strix1 GPU):**

| Kernel configuration per 4,096 tokens | `gu` ms | `down` ms | `rot` ms | Products (`count+place+rot+gu+down`) ms | + combine ms | Note |
|---|---:|---:|---:|---:|---:|---|
| A: Current M2 prod — 2 × (`r=2048`, `nm=64` native) | 12.25×2 | 6.80×2 | 2.04×2 | **42.27** (k6 pure) | 45.21 | Uses `native.place` + native gate |
| B: `r=4096, nm=64` stock guard (`p>16384` → kit place/kit `gu64`) | 23.63 | 12.35 | 4.32 | **40.50** | 43.45 | `nm=64` overlap kept, but kit `gu` slower |
| **C2: `r=4096, nm=64` widened native `place_w` + native gate** | **20.94** | **12.10** | **4.41** | **37.53** (k6 pure) / **37.37** (k5) | **40.47 / 40.30** | **−11.3% products vs A** (k6), also mixed k5+k6 −13% |
| D: `r=4096, nm=128` default stock rule (kit `gu128`) | 25.21 | 11.76 | 4.30 | **41.48** | 44.42 | Also disables `overlapJobs` (`plan.nm=1`) |

Caveat on C2 `gu` at `r=4096`: `PF_GATE` native gate hardcodes `H=5120, I=1152` and uses `gu_body<6,64>` — in a second standalone harness `gu_nat` measured 22.87 ms vs kit `24.35 ms`, still faster than kit `gu`. Microbench alone predicted P6's MoE `moe_prod` should improve by ~1.3–1.5 s per 64K.

**P5 `sparse_attn` (`n_idx=512`, `win=128`, FP4 compressed keys, `flags=14`):**

- Correctness: **100% bit-exact** on all 10 shapes (`ALL_EXACT=1`).
- Timing on strix1: `rows=1024` stock **1.88–1.90 ms** vs union **1.85–1.89 ms** (~1%); `rows=2048` stock **3.77 ms** vs union **3.61 ms** (~2.6–4.6%). Decode (`rows<=16, sp=8`) essentially unchanged (~0–4%, within noise).
- Ablation timings on stock (`rows=1024`): skipping loop `stage`+global key `load` saved ~0.30 ms; skipping FP4 decode ALU alone saved ~0.14 ms; skipping S WMMA saved ~0.46 ms; skipping PV WMMA (which also frees `kt` and raises occupancy to 2) saved ~0.57 ms. Padding `kt` row stride (20/24) made timings much worse. Increasing occupancy alone from 1→2 blocks/WGP via LDS union gave only ~1–4% because **the kernel is limited by serialized barrier/LDS round-trip dependency across its 40 sequential key chunks per workgroup**, not LDS capacity. The earlier estimate of ~1 s saved per 64K from 2 blocks/WGP was too optimistic.

### 12.3 Loopback A/B results (window `p65win-20261223T085717Z`)

2×2 factorial plus early and late M2 baselines. Every arm: fresh loopback restart (`interactive=0`, port `18143`, `LOOP_MAX=1`, `TINYERC1=1`, `DSPARK=1`, `protected` Engram reads, `TF_DS_FILL_SLICE_ROWS=1024`, `TF_DS_WEIGHT_CACHE=buffered` on rank 1), 1 warmup 64K + **6 timed cold 64K runs** (`cached_tokens = 0` on every listed run), L1 33-probe token-hash parity, 16K draft-vs-native parity (`DRAFT_PARITY 2/2`), and 1 concurrency run (cold 64K prompt while 2 decode streams run).

| Arm | Solo 64K all-6 median tok/s (s) | Solo range tok/s | Solo runs < 40 s (clean runs) median tok/s (s) | Concurrency prefill tok/s (s) | Decode ITL p95 during conc (ms) | L1 33-probe parity | Draft parity | Verdict |
|---|---:|---:|---:|---:|---:|---|---|---|
| `M2_base_a` (M2 prod) | **1,680** (39.13 s) | 1,286–1,853 | **1,800** (36.41 s) [n=3] | **1,333** (49.16 s) | 1,205 | 33/33 PASS | 2/2 | Baseline A |
| `P6_only` (4K chunk, nm64) | **1,157** (56.64 s) | 967–1,729 | 1,728 (37.92 s) [**n=1**] | **1,167** (56.16 s) | **8,663** | 33/33 PASS | 2/2 | **Rejected (−31% vs base A; bad ITL)** |
| `P5_only` (LDS sparse_attn) | **1,808** (36.26 s) | 1,334–1,841 | **1,824** (35.93 s) [n=4] | **1,336** (49.03 s) | 1,282 | 33/33 PASS | 2/2 | Neutral / within noise — not promoted |
| `P6_P5` (combined) | **1,264** (52.08 s) | 965–1,730 | 1,697 (39.38 s) [n=2] | **1,119** (58.57 s) | 2,432 | 33/33 PASS | 2/2 | Rejected (dragged down by P6) |
| `M2_base_b` (M2 prod late) | **1,586** (41.74 s) | 1,372–1,763 | **1,760** (37.24 s) [n=3] | **1,212** (54.05 s) | 2,142 | 33/33 PASS | 2/2 | Baseline B (QLC drift worse late) |

Individual solo `prefill_s` values (s):
- `M2_base_a`: `35.37, 36.41, 41.44, 36.83, 49.20, 50.92`
- `P6_only`: `37.92, 64.41, 56.62, 56.65, 47.37, 67.42`
- `P5_only`: `41.94, 49.13, 36.51, 35.85, 35.59, 36.01`
- `P6_P5`: `58.52, 39.38, 55.66, 67.98, 48.46, 37.88`
- `M2_base_b`: `37.54, 37.24, 47.79, 47.52, 45.94, 37.11`

![P5 and P6 loopback A/B results](figures-2026-12-23/fig_pf_p5_p6_results.png)

### 12.4 Why the numbers moved — rank-0 `zip_clocks` phase attribution

Extracting rank-0 `zipped` phase sums per 64K run from unit journals (`user_journal.jsonl`) and matching them to `cold.json` `prefill_s`:

- **P6's MoE win is real but smaller than everything it costs:**
  - `moe_prod` drops from **12.8–13.3 s → 11.4–11.9 s** (−1.4 s) and `moe_whole` from **~2.35 s → ~1.88 s** (−0.5 s) — matching the microbench direction.
  - But `x_attn` jumps from **0.2–0.4 s → 1.3–1.4 s** (+1.1 s) and `x_moe` from **0.5–0.9 s → 1.8–2.2 s** (+1.4 s), and `attn` rises ~0.5–0.8 s: larger 4,096-row chunks and 2,048-row attention halves overlap the TP collective gathers worse (the `fillSplit` `front` / `segment` collective overlap schedule and collective slot budgets were tuned around 1,024-row halves).
  - Even on P6's cleanest run (`37.92 s`, `eg_rows=0.77 s`, `x_engram=1.43 s`) its phase total is ~2.4 s heavier than M2's clean runs (`~33.1–33.6 s` vs P6 `~35.5 s`).
- **P6 massively amplifies Engram `x_engram` stalls:**
  - On M2 clean runs `x_engram` is **0.14–0.86 s** and `eg_rows` ~0.5 s. On M2 slow runs `x_engram` is **6.9–15.9 s** (`eg_rows` up to 6.8 s).
  - On **5 of 6 P6 runs**, cross-rank `x_engram` (rank 0 waiting on rank 1's Engram rows exchange) blows up to **10.6–31.1 s** (`P6_only` runs 1,2,3,5: `18.65, 18.97, 11.08, 31.05 s`). Each 4,096-row chunk does half as many, twice-as-large Engram layer-14 transfers (`prompt_engram` gather of 2× tokens) and doubles Engram bytes in flight at once — hitting cross-node RDMA / QLC gather stalls far harder and giving fewer overlap opportunities. Under concurrency this also produces **8,663 ms decode ITL p95** (decode starved behind multi-second Engram / collective stalls on 4K frames).
- **P5 is bit-exact and neutral on engine phases:**
  - P5's 4 clean runs have `attn` **11.01–11.71 s** (mean 11.24 s) vs M2_base_a's 3 clean runs **10.85–11.32 s** (mean 11.08 s) — the 1–4% isolated `sparse_attn` kernel saving does not measurably move the ~11 s `attn` phase (which is dominated by `exl3.gemm` EXL3 projections and other attention mixes, and within noise for a ~0.1 s kernel delta).
  - P5's higher all-6 median (1,808 vs 1,680 / 1,586) is **not attributable to P5**: P5's output bits are identical to stock and its clean-run phase totals (33.26–34.18 s) are indistinguishable from M2's clean runs (33.10–35.15 s). P5 simply drew 4 non-stall prompts out of 6 whereas the two M2 baselines drew 3/6 and 3/6 (M2 itself swung from 1,680 → 1,586 median within the hour). Concurrency is flat (`1,336 vs 1,333 t/s`, `49.03 vs 49.16 s`).
- **Operational note (honest log):** the first attempt to run this window collided with a still-finishing earlier chained window unit (`dsv41-pfc-win.service`) that restarted production `:18091` during our loopback run, causing TP handshake `FrameTooLong` conflicts; a later `systemd-run --collect` + `KillMode=mixed` outer wrapper also caused nested scope units to exit early. Both issues were diagnosed cleanly (all leftover processes/jobs cleared on both hosts, GPU lock and SMU status verified clean), outer units switched to proven `KillMode=control-group` without `--collect`, and `dsv41-p65-win.service` then ran the full 5-arm sequence and production restore to `rc=0`. Production was never left unrestored after cleanup.

### 12.5 Bottom line for the 2,400 tok/s goal after two full fix waves

Across both waves (7 distinct candidates tested on loopback, all L1 bit-exact or 33/33 hash-passing except the separate upstream `statusFn` crash noted in §11), **no prefill fix has yet beaten clean promoted M2 on clean runs (~35.3–36.8 s = ~1,780–1,855 tok/s)**:

- Engram host cache tweaks (O_DIRECT weights, rank-1 `RowSet` removal, flag-wait) and MoE shared-expert launch merging all regressed or were flat (§11).
- Bigger chunks with native `nm=64` MoE (`P6`) cut MoE `gu`/`moe_prod` time by ~1.4 s per 64K as microbenchmarked, **but lost more than that on cross-rank collective overlap and created massive `x_engram` stalls** — rejected.
- `sparseAttn` LDS occupancy (`P5`) is proven bit-exact at 2 blocks/WGP, **but `sparse_attn` is barrier/LDS-latency-chain bound, not occupancy bound** — kernel gain ~1–4%, engine gain within noise.

The measured non-stall GPU budget on rank 0 (`zip_clocks`) is **~32–34 s of phase time + ~2–3 s of un-overlapped gap/wait → ~35.4–36.8 s wall (~1,780–1,855 t/s)**, against **27.31 s (2,400 t/s)**. The remaining large blocks that must actually be attacked by kernel/fusion work (rather than cache flags, chunk size or occupancy) are:
1. **MoE `moe_prod` ~13.1 s on clean runs** — `gu` at `nm=64` (`12.25 ms` per 2K rows = ~28 TF/s / ~139 GB/s effective trellis weight bandwidth) needs a faster trellis decode / WMMA pipeline (e.g. reducing per-job decode overhead, better `kloop` pipelining, or cross-prompt grouped expert batching so weights decode once per >128 rows). Increasing job size (`nm=128`) or chunk size (`4096`) alone did not deliver end-to-end.
2. **Attention `attn` ~11.1 s on clean runs** — dominated by EXL3 `exl3.gemm` projections (`wq_a`, `wkv`, `wq_b`, `wo_a`/`wo_b` running at ~25–37 TF/s, ~9.1 ms per 2K layer-chunk): attention GEMM packing/fusion (`wq_a`+`wkv` single pass, `wo_a` packed across heads) and higher-throughput EXL3 `gemm` tiling are the direct lever (~1–1.6 s plausible target, to be microbenchmarked on strix1 first), not `sparse_attn` occupancy.
3. **QLC Engram tail variance (`x_engram` 0.2 s clean vs 6–31 s slow)** — the single biggest source of run-to-run and concurrency ITL variance. P6 showed cross-rank Engram transfer (`x_engram`) is sensitive to transfer chunking/sizing and RDMA collective contention; decoupling or pipelining the cross-node Engram exchange (smaller fixed-size pipelined slices rather than one 2×-larger exchange per layer, or isolating Engram RDMA transfer from bulk `prompt_gather` collectives sharing the 4 RDMA slots) is worth investigating over more page-cache flag tweaks.

---

## 13. MiaAI-Lab 2× DGX Sparks pattern review and third host/kernel optimisation pass (2026-12-23)

Full standalone assessment: `DS41-MiaAI-DGX-Sparks-Pattern-Assessment-2026-12-23.md` (and `deploy-18091/MIA_AI_DGX_SPARKS_PATTERN_ASSESSMENT.md` on the report branch). Implementation branch for non-promoted experiments: `agent/ds41-18091-concpf` (all flags default **off**, `test-dsv41-hip-host` RC=0).

### 13.1 MiaAI-Lab compatibility verdict (short form)
- The repo is a TensorFold CUDA fork sharing our engine's **Zig host lineage** (`lanes.zig`, `engram_io.zig`, `model.zig`, `prompt.zig`), so host I/O and scheduler patterns map cleanly in concept. Its kernels are CUDA `mma.sync` / Triton cubins.
- Their headline **2,906.7 t/s at 64K** (22.79 s TTFT on 2× GB10) relies on **`PF_DENSE_FP8=1` on-the-fly EXL3→FP8 E4M3 `QMMA.16832` Blackwell FP8 tensor cores**. We verified via `llvm-mc` that **gfx1151 has no FP8 WMMA instructions** (`v_wmma_f32_16x16x32_fp8_*` invalid). Their FP8 kernels cannot run on Strix Halo.

### 13.2 Strix 1 (`gfx1151`) microbenchmarks of FP16/WMMA equivalents — all negative
- **Pre-decoded `W_q` fp16 + kit Triton `tri._gemm`** (translating FP8's "decode outside GEMM" to FP16 WMMA; even assuming `W_q` is pre-decoded at zero cost): `wq_a` 0.530 vs stock `exl3.gemm` **0.381 ms**, `wq_b` 2.470 vs **1.318 ms**, `wo_b` 1.720 vs **1.184 ms** (`cos=1.000000` numerics match). `tri._gemm` is 17–25 TF/s vs `exl3.gemm` 25–36 TF/s on gfx1151.
- **`exl3.gemm` `BK`/`BM`/LDS occupancy variants** (all **bit-exact `diff=0`** because k-tile WMMA order is ascending): getting 3 blocks/WGP (LDS 18–22 KB, `BM=128`/`BK=1`) dropped `wq_a` from **36.8 → 24.9 TF/s** and `wo_b` from **37.0 → 26.5 TF/s**. `exl3.gemm` is bound by trellis decode + LDS traffic per row, not occupancy.
- **MoE `gu` (`pfmoe::gu_body`, production `native_pf_gate4/6`) variants** (all bit-exact `xd diff=0` at `K2=6, r=2048`): stock **11.145 ms**, 8-slot weight ring 11.551 ms, L1/L2 cached loads vs `nontemporal` 11.214 ms, both 11.656 ms, `PF_GA_GU=1` global A with `PF_GAD=3` 13.503 ms. `gu` is locally optimal.

### 13.3 Loopback A/B results (all L1 33/33 PASS; production M2 restored and verified on exact hashes `8449496b…` / `e9c53358…`)

| Candidate (flag / mode) | Window | Solo cold 64K vs stock M2 | Concurrency (`conc_one`) vs stock M2 | Verdict |
|---|---|---|---|---|
| `P2+P3` `FULL_MIXED` + `NODRAIN` (full 2,048 mixed chunks + non-draining HIP-event slice budgets) | `concpfwin-…155957Z` | not the target (conc test) | Conc prefill **1,406 vs 1,396 t/s** (flat); decode ITL during p95 **3,361 vs 1,216 ms** | Rejected (ITL tail ~2.8× worse) |
| `DPOOL` dedicated decode Engram pool (`TF_DS_ENGRAM_DECODE_POOL=1`) | `concpf2win-…162004Z` | 2 runs: 47.28, 36.24 s | Conc prefill **1,175 vs 1,395 t/s**; ITL p95 **2,898 vs 1,185 ms** | Rejected |
| `FULL_DPOOL` (`FULL_MIXED` + `DPOOL`, `NODRAIN` off) | `concpf2win-…162004Z` | 2 runs: 48.52, 48.45 s | Conc prefill **1,371 vs 1,395 t/s** (flat); ITL p95 1,234 vs 1,185 ms | Rejected |
| `FADV_RANDOM` (`POSIX_FADV_RANDOM` on Engram fds) — `ABBA` crossover on identical prompts | `fadvabba-…164925Z` | **Lost both paired cells:** prompts 6–9 median **39.98 vs 35.39 s** (M2); prompts 10–13 median **47.88 vs 36.28 s** (M2). Stock M2 ran 4/4 <36.5 s in both cells. | window 2 single conc run poor (1,090 t/s, ITL p50 1.14 s) | **Rejected** (window 2's solo median win was QLC time luck) |
| Rank-1 `TF_DS_WEIGHT_CACHE=off` on stock binaries (`ABBA` crossover) | `r1wcabba-…171100Z` | **Sign flips between cells:** Cell A median **37.92 vs 40.44 s** (better), Cell B median **48.63 vs 47.04 s** (worse). Pooled mean **43.42 vs 43.10 s**, max 62.29 vs 57.94 s. Rank-1 `eg_rows` 12–25 s bursts still occur without `RowSet`. | paired cell: **1,331 vs 1,405 t/s**, ITL p95 1,281 vs 1,179 ms (worse) | **Rejected** |

![Counterbalanced ABBA crossovers](figures-2026-12-23/fig_pf_host_pass_results.png)

### 13.4 What this establishes about the 2,400 t/s path on gfx1151
1. **GPU kernel compute floor is solid and local-optimum resistant to small kernel knobs:** `nonEG` (non-Engram phase sum) is **33.1–35.7 s** on every run across every host variant; clean wall is **~35.2–36.3 s (~1,807–1,862 t/s)**. Neither `exl3.gemm` occupancy/BK changes nor `gu` prefetch/cache-ring changes beat the kit kernels, and FP8 tensor cores do not exist on gfx1151.
2. **Solo variance below clean runs is rank-1 QLC Engram `pread` bursts:** on slow runs rank 1 `eg_rows` jumps from ~1.2 s to **12–25 s** and rank 0 waits in `x_engram`. Those bursts persist with `RowSet` off, and are not helped by `POSIX_FADV_RANDOM` (which makes it worse — kernel readahead was helping). Addressing that tail requires reducing physical QLC random-read demand (e.g. higher-rank Engram scale/row locality or keeping hot scales out of eviction pressure without streaming weight pages through cache) or overlapping Engram collectives in finer slices — not host page-cache flags.
3. **2,400 t/s (27.31 s) is still ~8 s (~22%) below clean GPU compute (~35.2–35.4 s).** With FP8 tensor cores unavailable on gfx1151 and `exl3.gemm`/`gu` locally tuned, closing that gap requires a fundamentally faster prefill arithmetic path (e.g. lower-precision weights only on an opt-in non-L1 profile, or a new decode-cheap weight format for prefill) rather than incremental WMMA tiling or host flags. No unverified promotion was made.
