# DS41 EXL3 v1 — StrixFold vs Loom TP2

Run `live-ab-1797249316` · Strix2 rank 0 + Strix1 rank 1 · text only · greedy · thinking and prompt cache off.

**Capacity:** two 524,288-token slots (524,270 usable each). **Deepest populated prompt:** 65,539 tokens, C1. No 512K performance or stability claim.

**Exact greedy parity:** 188 scored requests, 11,940 generated IDs. 22 unique prompts; 166 repeated requests checked against the first answer (10,449 IDs). No mismatches. Warm-ups excluded. This checks these prompts, not general accuracy.

## Short decode · median tok/s, six batches per cell

| Workload | StrixFold | Loom | Gain | Target +20–30% | Result |
| --- | --- | --- | --- | --- | --- |
| Native coding C1 | 32.69 | 40.14 | +22.8% | 39.23–42.50 | ≥20% |
| Native prose C1 | 32.41 | 39.77 | +22.7% | 38.89–42.13 | ≥20% |
| Native coding C2 | 57.59 | 64.43 | +11.9% | 69.11–74.87 | below |
| Native prose C2 | 51.88 | 57.04 | +10.0% | 62.25–67.44 | below |
| DSpark coding C1 | 86.13 | 95.48 | +10.9% | 103.35–111.97 | below |
| DSpark prose C1 | 46.68 | 49.87 | +6.8% | 56.01–60.68 | below |
| DSpark coding C2 | 104.78 | 109.89 | +4.9% | 125.74–136.22 | below |
| DSpark prose C2 | 71.70 | 76.86 | +7.2% | 86.04–93.21 | below |

C2 is aggregate, not per stream. Rates exclude the first token per request. Minimum C2 overlap: 1.011 s.

## Client and draft diagnostics · StrixFold / Loom

| Workload | TTFT ms | Per stream tok/s | Accepted | Tokens/round |
| --- | --- | --- | --- | --- |
| Native coding C1 | 241 / 223 | 32.69 / 40.14 | — | 1.00 / 1.00 |
| Native prose C1 | 211 / 202 | 32.41 / 39.77 | — | 1.00 / 1.00 |
| Native coding C2 | 350 / 331 | 30.12 / 33.79 | — | 1.00 / 1.00 |
| Native prose C2 | 315 / 293 | 26.87 / 29.59 | — | 1.00 / 1.00 |
| DSpark coding C1 | 247 / 228 | 86.13 / 95.48 | 90.2% / 91.5% | 5.33 / 5.39 |
| DSpark prose C1 | 214 / 204 | 46.68 / 49.87 | 58.0% / 58.7% | 2.17 / 2.17 |
| DSpark coding C2 | 361 / 342 | 58.76 / 61.32 | 94.6% / 96.2% | 4.94 / 4.94 |
| DSpark prose C2 | 317 / 302 | 37.73 / 40.77 | 64.1% / 64.2% | 2.24 / 2.24 |

## C1 short-prompt cost · weighted ms per operation

| Rows / operation | StrixFold | Loom | Time change |
| --- | --- | --- | --- |
| 1 | 30.83 | 25.00 | -18.9% |
| 2 | 37.61 | 34.17 | -9.1% |
| 3 | 44.54 | 38.80 | -12.9% |
| 4 | 46.37 | 47.44 | +2.3% |
| 5 | 53.25 | 46.66 | -12.4% |
| 6 | 59.79 | 52.54 | -12.1% |
| draft | 5.26 | 4.97 | -5.6% |

Negative time change is faster. Width 1 pools one-row rounds; widths are not isolated kernel timings.

## Prefill · prompt tok/s

| Mode | N/engine | StrixFold | Loom | Gain | Swap-out pages S / L |
| --- | --- | --- | --- | --- | --- |
| Native warmed 2K | 3 | 1,691.5 | 1,890.0 | +11.7% | 0 / 0 |
| Native warmed 8K | 3 | 1,829.2 | 2,087.1 | +14.1% | 0 / 0 |
| Native 16K | 1 | 1,593.1 | 2,033.0 | +27.6% | 0 / 0 |
| Native 64K | 1 | 1,514.5 | 1,777.0 | +17.3% | 0 / 759 |
| DSpark 2K | 1 | 1,112.5 | 1,400.4 | +25.9% | 0 / 0 |
| DSpark 8K | 1 | 872.4 | 1,751.6 | +100.8% | 9736 / 210 |
| DSpark 16K | 1 | 1,220.9 | 1,789.8 | +46.6% | 0 / 0 |
| DSpark 64K | 2 | 1,083.3 | 1,338.6 | +23.6% | 4297 / 0 |
| Draft off, resident 64K | 1 | 1,214.2 | 1,259.2 | +3.7% | 176 / 0 |

## Decode after 65,539 input tokens · 48 outputs

| Mode | Stock runs | Loom runs | Stock median | Loom median | Gain |
| --- | --- | --- | --- | --- | --- |
| Native 64K | 31.62 | 37.52 | 31.62 | 37.52 | +18.7% |
| DSpark 64K | 40.50, 37.88 | 33.28, 38.58 | 39.19 | 35.93 | -8.3% |
| Draft off, resident 64K | 30.32 | 36.29 | 30.32 | 36.29 | +19.7% |

Single observations and two-run medians are diagnostic. Swap counts are host-wide, not attributable to one process. Inspect both rank logs for stalls before treating long-prompt differences as stable.

## Isolated RoCE · median of three ib_write_bw trials

| Bytes | Queue depth | Direction | Gb/s |
| --- | --- | --- | --- |
| 20480 | 1 | duplex sum | 30.14 |
| 20480 | 16 | duplex sum | 93.64 |
| 122880 | 1 | duplex sum | 67.74 |
| 4194304 | 1 | duplex sum | 93.22 |
| 20971520 | 1 | duplex sum | 91.56 |
| 20971520 | 1 | one-way | 46.01 |

Typical `ib_write_lat`: 64 B: 2.67 µs; 20,480 B: 9.15 µs; 122,880 B: 26.24 µs; 258,560 B: 48.95 µs.

Network rates are **per direction**: mean of the two TX deltas divided by request wall time. Reference: 45.78 Gb/s (half the 20 MiB duplex sum). This is request-average throughput, not active-transfer utilization. Other unicast includes control traffic.

## Decode transport · StrixFold / Loom

| Workload | RDMA Gb/s | Other Gb/s | Writes/output | Reference used |
| --- | --- | --- | --- | --- |
| Native coding C1 | 0.752 / 0.947 | 0.030 / 0.000 | 82.97 / 84.00 | 1.6% / 2.1% |
| Native prose C1 | 0.713 / 0.874 | 0.000 / 0.000 | 83.00 / 84.00 | 1.6% / 1.9% |
| Native coding C2 | 1.340 / 1.550 | 0.053 / 0.000 | 41.99 / 43.02 | 2.9% / 3.4% |
| Native prose C2 | 1.172 / 1.272 | 0.000 / 0.000 | 42.02 / 43.02 | 2.6% / 2.8% |
| DSpark coding C1 | 1.806 / 2.160 | 0.065 / 0.000 | 18.61 / 19.64 | 3.9% / 4.7% |
| DSpark prose C1 | 1.366 / 1.471 | 0.000 / 0.000 | 43.23 / 44.22 | 3.0% / 3.2% |
| DSpark coding C2 | 2.434 / 2.630 | 0.091 / 0.000 | 11.04 / 12.04 | 5.3% / 5.7% |
| DSpark prose C2 | 2.033 / 2.204 | 0.000 / 0.000 | 22.04 / 23.02 | 4.4% / 4.8% |

## Prefill transport · 64K includes the decode tail

| Workload | RDMA Gb/s | Other Gb/s | RDMA share | Reference used |
| --- | --- | --- | --- | --- |
| Stock Native warmed 8K | 0.19 | 13.02 | 1.45% | 0.4% |
| Loom Native warmed 8K | 14.35 | 0.86 | 94.34% | 31.3% |
| Stock Native 16K | 0.09 | 11.34 | 0.76% | 0.2% |
| Loom Native 16K | 13.89 | 0.84 | 94.30% | 30.3% |
| Stock Native 64K | 0.04 | 10.42 | 0.36% | 0.1% |
| Loom Native 64K | 11.70 | 0.71 | 94.28% | 25.6% |
| Stock DSpark 8K | 0.09 | 6.21 | 1.45% | 0.2% |
| Loom DSpark 8K | 12.07 | 0.72 | 94.35% | 26.4% |
| Stock DSpark 16K | 0.07 | 8.69 | 0.75% | 0.1% |
| Loom DSpark 16K | 12.23 | 0.74 | 94.31% | 26.7% |
| Stock DSpark 64K | 0.04 | 7.56 | 0.52% | 0.1% |
| Loom DSpark 64K | 8.88 | 0.54 | 94.29% | 19.4% |
| Stock Draft off, resident 64K | 0.03 | 8.40 | 0.36% | 0.1% |
| Loom Draft off, resident 64K | 8.35 | 0.51 | 94.28% | 18.2% |

## Loom slot experiment · native, four slots, three samples each

| Arm | KiB/slot | Input | Other MB/direction | Prompt tok/s |
| --- | --- | --- | --- | --- |
| B0 | 20544 | 2048 | 105.659 | 1890.0 |
| B0 | 20544 | 8192 | 422.623 | 2087.1 |
| B25 | 25664 | 2048 | 0.011 | 1894.7 |
| B25 | 25664 | 8192 | 0.035 | 2062.5 |
| B1 | 20544 | 2048 | 105.657 | 1876.7 |
| B1 | 20544 | 8192 | 422.621 | 2075.6 |

## Main arms · GiB, ranks 0 / 1

| Arm | Engine peak at health probe | Peak GTT | Min available | RoCE retransmits |
| --- | --- | --- | --- | --- |
| N | 100.28 | 101.12 / 103.01 | 9.72 / 5.71 | 1 |
| S | 104.08 | 104.97 / 107.28 | 7.36 / 2.29 | 1 |
| L | 99.00 | 99.85 / 101.80 | 12.32 / 6.60 | 3 |
| D | 102.81 | 103.71 / 105.97 | 8.61 / 4.05 | 0 |

## Assessment of the recorded baseline

Only short **native C1** clears +20% consistently. Preserve it. C2 scales less well, and DSpark's high code acceptance does not translate into proportional throughput. After 65,539 prompt tokens, speculative Loom was slower than stock on the two-run median and slower than native Loom in one trial. The order flipped on repeat. Both engines logged multi-second waits during long prefill; Strix1 also paged during stock runs. Do not extrapolate to 512K.

1. **Verify widths 2–6 first.** Profile attention, MoE, quantized projections and collective waits by width. Width 4 took longer on Loom, unlike width 1. Compare time per committed token, not just acceptance. The width mix changes with prompt and scheduler.
2. **Check speculation profitability** against both unloaded native and draft-off with the drafter resident. Stratify by populated context, C1/C2 and code/prose. Include the draft pass, verification, replay and any wait. Prefer bypass when speculative time per committed token is worse; test the policy before enabling it.
3. **Profile C2 scheduling.** Preserve both individual rates and aggregate makespan; record combined row widths, overlap and which stream finishes first. Don't optimize aggregate by starving one stream.
4. **Investigate prefill stalls before sizing more RDMA buffers.** The 25 MiB Engram gather exceeded the original Loom slot. Increasing slots removed nearly all other unicast traffic but did not beat both 8K controls. Keep 20,544 KiB unless new evidence changes that. Decode's small writes justify measuring latency and overlap, not a conclusion that the link is saturated.

## Reproduce the comparison in omp

Local development profile, not a model-card benchmark. The numeric tables above are a frozen reference, **not** substitute data for a new build. Source: `~/loom/deepseek-v4.1-flash/build/live-ab-1797249316/` on Strix1, 2026-12-14 UTC. Inputs: arm JSONL ledgers, health snapshots and the isolated perftest section of `summary.json`. The original run used deployment `0145d7f1e594` and the local native-HIP fork; the archive does not establish an immutable Loom binary digest.

### Offline replay (no GPU or network)

```bash
export LOOM_SKILL_DIR="$HOME/.omp/agent/skills/loom-benchmark"
S="$LOOM_SKILL_DIR/scripts"
ROOT="$HOME/loom/deepseek-v4.1-flash/build"
python3 "$S/ds41_report.py" "$ROOT/live-ab-1797249316"
```

### Live collection

Use Strix1 as the client. Requires Python 3.10+, `ssh strix2` without prompts, `ethtool`, `perftest`, both hosts' GPU sysfs and mlx5 counters, port 1 on `rocep101s0` (GID 5, MTU 4096), `enp101s0np0` and the dedicated peer address `10.10.10.102`. The client does **not** take over a service, change memory policy, or launch/stop engines. Only run on a reserved pair. Record checkpoint revision, both binaries' SHA-256, kernel kit, launch args, driver, CPU affinity, NIC/PCIe settings and power policy with each campaign. Save rank logs beside each ledger. Never overwrite an arm or mix different candidate builds.

1. Use the same EXL3 checkpoint and tokenizer, TP2, Strix2 rank 0 and Strix1 rank 1. Start stock first. Use the deployed `tfp/run/conf/serve.conf` and `tools/dsv41-hip/serve_lib.sh` on both ranks. Keep original StrixFold memory settings. Acquire `/var/tmp/halo-gpu.lock` on both ranks, check idle hosts and free ports before launch, use separate capped scopes (recorded: `MemoryMax=111G`, `MemorySwapMax=0` each), monitor system memory, GTT and swap, and retain the operator's pressure watchdog. Do not force-kill an active batch. Stop and drain both ranks between launches, except D → DX.
2. Match `CONTEXT=524288 STREAMS=2 PARALLEL=2 POOL=1048576 COLL_KIND=rdma MAX_TOKENS=256`, text only, `PROMPT_CACHE_GIB=0 PROMPT_DISK_GIB=0`, greedy with thinking off. Rank 0 HTTP loopback port 18141, TP port 29741. Expose via a management tunnel on Strix1: `ssh -N -L 19141:127.0.0.1:18141 strix2`. Keep the link free of unrelated traffic. Wait for `/health` and an untimed response. Confirm the rank logs agree with the intended binaries, slots, drafter and settings; `/health` alone cannot distinguish resident bypass from a native launch.
3. Stock model ID `dsv41`: original kit and ROCr settings, 8 × 4,352 KiB slots. Loom ID `dsv41-loom`: `~/loom/deepseek-v4.1-flash/host/zig-out/native-hip/bin`, `L2_PREFETCH=1 GPU_STRICT=1 HC_INLINE=1 COLL_SLOT_KIB=20544`; pass `TF_DS_POLICY=off TF_DS_INDEX_TOPK=1 TF_DS_SPARSE_INDEX=1 TF_COLL_SLOTS=4 TF_DS_SCALE_WARM=0` to both workers and `HSA_USERPTR_FOR_PAGED_MEM=0` to Loom rank 1 only. Only B25 changes slot size. Treat this as a system comparison, not attribution to a single kernel.
4. Prepare a **new** directory; run the client once per row **after** configuring the corresponding service. Never loop the labels against one unchanged service.

```bash
RUN="$ROOT/ds41-$(date -u +%Y%m%dT%H%M%SZ)"
measure() { python3 "$S/ds41_tp2.py" "$RUN" "$1"; }
measure N  # first arm only, against the stock native server
```

| Order | Command | Resident model | Timed work |
|---|---|---|---|
| 1 | `measure N` | Stock, `DRAFTS=0` | Initial native matrix |
| 2 | `measure S` | Stock, `DRAFTS=1` | Initial DSpark matrix |
| 3 | `measure L` | Loom, `DRAFTS=0` | Initial native matrix |
| 4 | `measure D` | Loom, `DRAFTS=1` | Initial DSpark matrix |
| 5 | `measure DX` | Keep D resident | Reverse short order, 64K draft off then on |
| 6 | `measure SX` | Reload stock, `DRAFTS=1` | Matched reverse and resident bypass |
| 7 | `measure B0` | Reload Loom native | Short control and warmed prefill |
| 8 | `measure B25` | Loom native, 25,664 KiB | Warmed prefill only |
| 9 | `measure B1` | Loom native, restore 20,544 KiB | Warmed prefill only |
| 10 | `measure NX` | Reload stock native | Short control and warmed prefill |

After draining both services, keep the pair reserved for isolated link calibration. `calibrate` requires both GPU locks free and perftest TCP port 18851. Release the machines and tunnel afterwards. A missing arm, counter reset, failed parity check or non-overlapping C2 invalidates scoring. Keep failed ledgers separate; retry in a fresh directory, never append selected successes.

```bash
measure calibrate
python3 "$S/ds41_report.py" "$RUN" > "$RUN/report.md"
```

### Workload and scoring contract

- Exact prompt generator: `ds41_tp2.py` (`texts`, `document`, `cases`). Short requests use `[bench v1 r{rep} {category} c{clients} s{stream}] ` followed by the same `merge_intervals` Python task or refrigerator explanation. The tag is part of the prompt. Input lengths are 48 and 37 respectively. Use distinct simultaneous clients at a barrier. Untimed 24-token coding warm-up per concurrency on fresh decode runs, then three repetitions per workload, 80 output tokens each. Pair N+NX vs L+B0, S+SX vs D+DX; never include B25/B1 in decode. No best-of selection.
- Prefill uses seeded synthetic word-number documents, **not** natural-document or retrieval tests. Initial matrix: 2,048 / 8,192 / 16,384 inputs with one generated token, then 65,539 with 48 generated tokens. Warmed prefill: exclude a 2K warm-up, alternate 2K/8K three times. Compare NX to B0 separately from initial engine passes. Use observed prompt counts, not the `long65536` label. The long summary instruction adds three tokens. B0 → B25 → B1 is an isolated buffer experiment.
- Require completed streams, greedy token IDs, expected prompt/output counts, no cached tokens, no thinking, and the requested drafting mode. Hash prompt bytes, compare complete token arrays, exclude negative repetitions. Count `usage.completion_tokens`, never SSE events. Report the first divergent index and reject failed results.
- Decode = `(sum(output) − clients)/(last DONE − earliest first content)`. C2 must overlap but includes the slower tail; it is **not** a steady-state common-window rate. Per-stream = mean of individual `(output−1)/(DONE−first content)` per batch. TTFT is client first content minus start. One-output prefill = prompt tokens / request wall; long prefill = prompt tokens / TTFT. Take medians of batch rates. Acceptance = total accepted / total drafted; tokens/round = total post-first tokens / total rounds. Sum `proposer` milliseconds and counts by width before division.
- Collect both directions' mlx5 counter deltas around each batch (120 ms settle outside wall time). Use `tx_vport_rdma_unicast_bytes` and `tx_vport_unicast_bytes` separately. RDMA share = RDMA / (RDMA + other unicast); divide mean bytes × 8 by seconds and 1e9 for Gb/s. Mean `rx_write_requests` per output counts operations, not bandwidth. Keep physical byte, pause, ECN, retransmit, sequence/timeout and host swap deltas. Sample GTT and busy state every 400 ms. Flag power changes, other workloads and stalls; never silently discard slow rows.
- **Decision:** score each workload against fresh stock: `100 × (candidate / stock − 1)`. Minimum +20%, stretch +30%. Also compare the candidate against the previous kept Loom build on identical inputs. Change one variable, bracket it with controls, require a repeatable target win over both and investigate any native regression beyond 3%. Reject token divergence. A single fast prefill or a higher acceptance percentage is not sufficient. For a full-context claim, separately populate 128K, 256K and near-capacity contexts with output headroom and exercise both slots concurrently; keep those results outside this v1 matrix.
