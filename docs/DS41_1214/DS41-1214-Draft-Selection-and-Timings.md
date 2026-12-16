# DeepSeek V4.1 Flash 1214 EXL3 — draft selection and timing ledger

15 December 2026 UTC · Strix4 head / Strix3 worker · `dsv41-1214-loom` · [measurement ledger](draft-20261215T023455Z/results.json)

**Decision: keep the compact 1214 service and its existing confidence scheduler.** No new policy cleared both the two-client prose and coding controls. The isolated patch and price profiles are archived, not installed. Port `18089` is serving DSpark on Strix4 with Strix3 as worker. No changes to Strix1/2 serving.

## Decision table

All throughput cells are aggregate tok/s. Paired comparisons further down use the same prompt and repetition in A; a median ratio need not equal a ratio of medians. Hold = independent C2 prose, six fixed prompts in three pairs, run forward then reverse. The short benchmark uses the three tagged variants of each task, not six independent samples.

| Arm | C1 code | C1 prose | C2 code | C2 prose | C2 hold | C2 useful/draft s | C2 end skew ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 98.100 | 49.144 | 129.260 | 67.955 | 61.648 | 181.747 | 76.643 |
| B | 91.477 | 44.874 | 124.272 | 60.459 | 60.607 | 171.278 | 91.234 |
| C | 97.707 | 48.979 | 118.124 | 66.177 | 60.291 | 202.700 | 36.707 |
| D | 97.423 | 52.659 | 120.592 | 68.301 | 62.606 | 161.167 | 76.489 |
| A2 | 97.882 | 49.035 | 128.472 | 67.751 | 61.900 | 181.721 | 75.909 |

### Native regression guard

X disables drafting per request while DSpark is loaded. It is not the same experiment as N with the head absent. An isolated candidate losing over 3% on any native control is not eligible. Native no-head results are historical; this run compares resident bypass.

| Arm | C1 code | C1 prose | C2 code | C2 prose | Worst Δ vs A % |
|---|---:|---:|---:|---:|---:|
| A X | 39.584 | 39.540 | 63.735 | 57.859 | 0.000 |
| B X | 39.644 | 39.661 | 64.305 | 58.306 | 0.153 |
| C X | 39.629 | 39.697 | 64.377 | 58.568 | 0.115 |
| D X | 39.631 | 39.653 | 64.277 | 58.541 | 0.119 |
| A2 X | 39.687 | 39.678 | 64.342 | 58.530 | 0.261 |

### Paired results

| vs A | Cell | Paired median Δ % | Wins of 6 | Min Δ % | Max Δ % |
|---|---:|---:|---:|---:|---:|
| B | coding1 | -7.253 | 0 | -13.995 | -0.539 |
| B | prose1 | -9.291 | 0 | -15.441 | -5.867 |
| B | coding2 | -3.765 | 1 | -5.738 | 11.596 |
| B | prose2 | -11.926 | 0 | -19.779 | -5.355 |
| B X | coding1 | 0.251 | 5 | -0.053 | 0.913 |
| B X | prose1 | -0.024 | 2 | -14.458 | 1.451 |
| B X | coding2 | 0.218 | 4 | -3.710 | 1.002 |
| B X | prose2 | 0.460 | 5 | -0.840 | 1.567 |
| B | hold2 | -0.513 | 2 | -11.648 | 0.898 |
| C | coding1 | -0.111 | 2 | -26.529 | 0.273 |
| C | prose1 | 0.243 | 3 | -0.499 | 1.803 |
| C | coding2 | -8.302 | 1 | -13.298 | 4.139 |
| C | prose2 | -4.329 | 0 | -5.377 | -2.373 |
| C X | coding1 | 0.148 | 5 | -13.416 | 0.754 |
| C X | prose1 | 0.415 | 5 | -0.124 | 1.545 |
| C X | coding2 | 0.638 | 5 | -4.340 | 1.459 |
| C X | prose2 | 0.806 | 5 | -3.010 | 2.092 |
| C | hold2 | -2.153 | 1 | -5.264 | 3.146 |
| D | coding1 | -0.668 | 2 | -7.590 | 1.864 |
| D | prose1 | 5.917 | 5 | -10.254 | 10.109 |
| D | coding2 | -1.448 | 0 | -13.860 | -0.055 |
| D | prose2 | -1.747 | 2 | -2.639 | 1.060 |
| D X | coding1 | 0.105 | 3 | -8.762 | 0.812 |
| D X | prose1 | 0.445 | 4 | -0.280 | 1.367 |
| D X | coding2 | 0.527 | 4 | -3.081 | 1.499 |
| D X | prose2 | 0.794 | 5 | -1.168 | 1.776 |
| D | hold2 | 2.127 | 4 | -3.400 | 4.510 |
| A2 | coding1 | -0.264 | 1 | -1.467 | 1.665 |
| A2 | prose1 | 0.756 | 4 | -20.156 | 2.582 |
| A2 | coding2 | -0.511 | 1 | -0.903 | 6.430 |
| A2 | prose2 | -0.049 | 3 | -0.631 | 0.574 |
| A2 X | coding1 | 0.266 | 4 | -14.885 | 1.258 |
| A2 X | prose1 | 0.265 | 5 | -0.075 | 1.405 |
| A2 X | coding2 | 0.436 | 5 | -6.364 | 1.696 |
| A2 X | prose2 | 1.153 | 6 | 0.472 | 2.160 |
| A2 | hold2 | 0.816 | 5 | -0.360 | 3.469 |

### Warm repeat of D (DSpark only)

| Cell | D tok/s | D2 tok/s | D2 paired Δ vs A % | D2 wins of 6 |
|---|---:|---:|---:|---:|
| coding1 | 97.423 | 97.661 | -0.829 | 2 |
| prose1 | 52.659 | 50.784 | 0.969 | 4 |
| coding2 | 120.592 | 127.938 | -0.930 | 1 |
| prose2 | 68.301 | 67.211 | -1.363 | 1 |

D2 unseen prose: 61.881 tok/s vs A 61.648; bypass 56.409.

## Why these changes were tested

**C2 prose is the weak point.** A delivers 67.955 tok/s vs 72.927 for historical StrixFold, despite a 5.549 vs 6.128 ms draft pass and 47.505 vs 50.163 ms verify. The difference is yield: 472 vs 424 verifier rounds for 948 delivered post-first tokens. Useful draft throughput is 181.747 vs 201.672 tokens per draft-second (5.502 vs 4.959 ms per useful token). First rejects/pass: 31.99% vs 24.29%. The older engine generated a different continuation; this is a performance comparison, not proof that its head would predict the 1214 continuation better.

**B — per-request calibration rejected.** Raw probabilities already track conditional acceptance fairly well. Brier worsened from 0.17939 to 0.18763 on C2 prose and 0.17982 to 0.19033 on unseen prose. Delivered yield fell from 2.008 to 1.979. All six matched C2 prose batches lost. Host swap-out activity was higher during this run, so the entire wall-time loss cannot be attributed to the algorithm. Poorer confidence forecasts independently argue against promotion.

**C — wider proposals rejected.** In A the physical 6→8 row step looked cheap (48.33→50.08 ms), but A saw only 15 two-client eight-row steps. In C the scheduler sent 183 such steps in the short DSpark phase alone, at 55.59 ms median. The traffic mix changed. C gave 202.700 useful tokens per draft-second, narrowly above historical stock, and cut finish skew to 36.71 ms. Yet C2 prose verify rose to 52.85 ms, all six matched batches lost, and C2 code fell to 118.12 tok/s. Proposer-only improvement is not a serving win.

**D — narrower shared prefixes, more three-draft solo windows.** One request gained on the tagged prose workload: delivered output 474 / 215 = 2.205 tokens per verify versus 474 / 232 = 2.043 in A, with fewer first misses. Under two clients the same curve raised prose acceptance from 53.12% to 57.95% and cut verify to 44.78 ms, but took 504 rounds instead of 472. Its warm repeat won only one of six C2 prose batches and one of six C2 coding batches vs A. The first run had 309.68 and 186.93 ms physical 2×8 outliers. D2 is the additional complete warm DSpark matrix and holdout on the D process; no separate native run. A single price table is not a robust way to capture the solo benefit.

**Next useful experiment:** price a solo window separately from a shared verification step, then test on varied solo prose before enabling it. For C2, log first-choice versus runner-up coverage at reached positions and profile slow eight-row steps with correlated Engram read, graph capture and collective clocks. Verify before claiming an RDMA root cause. At A only 10.46% of attributed cycle time is drafting: even free proposals at the same delivered yield would imply about 84.6 tok/s at perfect overlap, below the 87.51 tok/s lower target. Improving first-choice accuracy or reducing verification time is necessary.

### Closing control vs stock

| Cell | Stock D tok/s | A2 D tok/s | Δ % | A2 draft ms | A2 verify ms | Stock first miss % | A2 first miss % |
|---|---:|---:|---:|---:|---:|---:|---:|
| coding1 | 90.099 | 97.882 | 8.638 | 4.668 | 49.526 | 0.000 | 5.560 |
| prose1 | 47.420 | 49.035 | 3.404 | 4.546 | 37.637 | 30.000 | 32.760 |
| coding2 | 106.083 | 128.472 | 21.105 | 6.489 | 57.678 | 3.090 | 6.250 |
| prose2 | 72.927 | 67.751 | -7.097 | 5.503 | 47.488 | 24.290 | 32.070 |

Only two-client coding clears +20%. Measured A2 two-client prose remains 19.76 tok/s below +20% and 27.05 below +30%. The greater return is in getting more verified tokens out of each shared round, not minimizing pass time or maximizing the acceptance percentage in isolation.

## What was measured

Checkpoint `8aa45ea4118eefed38765e226634c1ea4e34279a`; bundle `787f1ff4cc06cd4bbb22dba594df097c4d64a37846880d5700a6f32acbb1cf0e`. TP2 RoCE, two 524,288-token slots (524,270 usable each), 1,048,576 total pool, compact verification, HC inline, scale warm, mixed slices 1,024. Greedy streaming chat, no thinking or prompt cache, 80 output tokens each. C1 is a single active request on the same two-slot engine. C2 starts two clients together; each must overlap. All widths still pass through the original exact verifier. C1 and C2 are tagged differently, so these are **not** identical continuations across concurrency levels.

Raw runs: [draft-20261215T023455Z/](draft-20261215T023455Z/). `Q.jsonl` DSpark, `X.jsonl` resident bypass, `hold.jsonl` out-of-sample DSpark, `before/holdX.jsonl` out-of-sample bypass. Each record includes token IDs; standard rows include hardware counters. The [driver](draft-20261215T023455Z/measure.py) uses the omp `loom-benchmark/scripts/ds41_tp2.py` protocol; [held-out prompts](draft-20261215T023455Z/hold.py) are descriptive scenes, plain-language explanations and letters. The tagged prose benchmark asks about refrigerator cooling. Do not treat repeated prompts as independent workload diversity.

### Candidate design

- **A / before:** deployed compact binaries and costs on loopback. `trace` requested for measurement, but the original two-slot admission guard did not enable the per-position policy. Physical-width timing is independent of that guard. This is the unchanged raw-confidence scheduler.
- **B / adaptive:** [tested source patch](draft-20261215T023455Z/adaptive.patch). Per-request online correction of the conditional confidence for each reached depth and confidence band; existing prefix-survival allocator chooses the window. No skip-head cooldown on shared rounds, no changed native or sampler math. The trial is a ranking change, not new proposal weights.
- **C / plateau:** original binary and raw confidences. Lower the 7/8-row costs only, based on the small observed 6→8 step.
- **D / narrow:** original binary. Lower the 4/5-row costs only, to price the 4→6 step at 4 ms per extra row rather than 2.35. This favors a shorter prefix when marginal confidence is low.
- **A2 / restore:** unmodified public binary and pricing, no private width logging. It brackets the private experiments but uses the dashboard network path rather than loopback over SSH.

| Rows | A/B/A2 price ms | C price ms | D price ms |
|---|---:|---:|---:|
| 1 | 32.700 | 32.700 | 32.700 |
| 2 | 39.700 | 39.700 | 39.700 |
| 3 | 45.700 | 45.700 | 45.700 |
| 4 | 51.100 | 51.100 | 47.800 |
| 5 | 54.000 | 54.000 | 51.800 |
| 6 | 55.800 | 55.800 | 55.800 |
| 7 | 60.000 | 57.000 | 60.000 |
| 8 | 64.000 | 57.800 | 64.000 |
| 9 | 68.200 | 68.200 | 68.200 |
| 10 | 72.000 | 72.000 | 72.000 |
| 11 | 75.800 | 75.800 | 75.800 |
| 12 | 79.200 | 79.200 | 79.200 |
| 13 | 83.000 | 83.000 | 83.000 |
| 14 | 86.800 | 86.800 | 86.800 |
| 15 | 90.600 | 90.600 | 90.600 |
| 16 | 94.400 | 94.400 | 94.400 |

## Exactness and limits

All 396 standard short replies (31,680 token IDs; 18 distinct tagged prompts) and 84 held-out replies (6,720 token IDs; 6 distinct prompts) matched the corresponding resident-bypass output exactly. Counts include the reference replies, not the warmups. `make ranks` built B; `test-dsv41-hip-host`: 331 passed, 8 skipped, 80/80 build steps. Both production ranks matched the original pins. Final API smoke: 24 tokens, 19 drafted, 19 accepted; exact reference prefix.

These are short greedy requests, not a loaded 512K test or a soak. No claim for sampling, grammar-constrained requests, or TTFT on a full cache. One earlier **pre-compact** 65,539-input repeat diverged at output token 7. A later compact control matched four 48-token tails. The long data below are historical and diagnostic only; none qualify the candidates at long context. RDMA and GPU behavior are not inferred from short token parity.

## Current per-workload timings

Six measured batches per row. Latencies in ms. TPS is sum of (output count − 1) divided by last completion minus earliest first token. TTFT is the median of per-batch means. Skew measures first-token separation; wall = admission through last completion. Prefill is the median server prefill across individual requests. The pass and verify columns are weighted by **participating streams**, not sums of concurrent work. A shared pass counts once per participating stream. Drafting is bypassed for X.

| Arm | Cell | tok/s | Stream tok/s | Wall | Decode | Prefill | TTFT | Skew | Draft | Verify | RDMA Gbit/s/dir |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | coding1 | 98.100 | 98.100 | 1034.185 | 805.300 | 226.923 | 229.382 | 0.000 | 4.694 | 49.417 | 1.992 |
| A | prose1 | 49.144 | 49.144 | 1809.989 | 1607.536 | 199.854 | 201.875 | 0.000 | 4.589 | 36.203 | 1.343 |
| A | coding2 | 129.260 | 66.559 | 1453.780 | 1222.339 | 226.357 | 342.028 | 224.388 | 5.471 | 58.658 | 2.832 |
| A | prose2 | 67.955 | 36.883 | 2527.012 | 2325.086 | 199.486 | 301.866 | 198.646 | 5.549 | 47.505 | 1.973 |
| A X | coding1 | 39.584 | 39.584 | 2221.230 | 1995.776 | 223.040 | 224.851 | 0.000 | 0.000 | 25.301 | 0.861 |
| A X | prose1 | 39.540 | 39.540 | 2195.921 | 1998.007 | 195.103 | 197.906 | 0.000 | 0.000 | 25.348 | 0.796 |
| A X | coding2 | 63.735 | 33.345 | 2706.413 | 2479.018 | 223.966 | 337.678 | 224.214 | 0.000 | 28.553 | 1.410 |
| A X | prose2 | 57.859 | 29.793 | 2934.230 | 2730.762 | 195.200 | 296.094 | 193.283 | 0.000 | 32.275 | 1.188 |
| A hold | prose2 | 61.648 | 33.313 | 2707.763 | 2563.028 | 142.344 | 221.452 | 140.432 | 5.540 | 47.096 | — |
| B | coding1 | 91.477 | 91.477 | 1107.533 | 864.068 | 238.089 | 239.734 | 0.000 | 4.926 | 53.465 | 1.870 |
| B | prose1 | 44.874 | 44.874 | 1972.436 | 1760.485 | 209.328 | 211.906 | 0.000 | 4.643 | 41.029 | 1.243 |
| B | coding2 | 124.272 | 69.103 | 1514.878 | 1271.409 | 239.598 | 358.537 | 241.788 | 5.413 | 59.654 | 2.718 |
| B | prose2 | 60.459 | 32.492 | 2828.213 | 2613.588 | 207.242 | 313.757 | 204.360 | 5.717 | 53.661 | 1.768 |
| B X | coding1 | 39.644 | 39.644 | 2217.092 | 1992.726 | 222.083 | 224.193 | 0.000 | 0.000 | 25.211 | 0.863 |
| B X | prose1 | 39.661 | 39.661 | 2188.821 | 1991.897 | 194.776 | 197.097 | 0.000 | 0.000 | 26.206 | 0.799 |
| B X | coding2 | 64.305 | 32.654 | 2684.262 | 2457.060 | 221.207 | 334.317 | 220.016 | 0.000 | 28.861 | 1.421 |
| B X | prose2 | 58.306 | 29.689 | 2907.794 | 2709.911 | 193.776 | 293.093 | 192.441 | 0.000 | 32.116 | 1.199 |
| B hold | prose2 | 60.607 | 33.134 | 2742.953 | 2607.157 | 143.402 | 219.591 | 147.533 | 6.362 | 47.688 | — |
| C | coding1 | 97.707 | 97.707 | 1038.308 | 808.585 | 227.400 | 229.748 | 0.000 | 4.679 | 52.717 | 1.984 |
| C | prose1 | 48.979 | 48.979 | 1815.105 | 1612.935 | 199.560 | 201.795 | 0.000 | 4.551 | 36.059 | 1.351 |
| C | coding2 | 118.124 | 63.994 | 1566.514 | 1337.581 | 225.695 | 341.220 | 224.023 | 5.537 | 59.023 | 2.666 |
| C | prose2 | 66.177 | 34.678 | 2590.737 | 2387.600 | 198.923 | 300.649 | 197.353 | 5.553 | 52.853 | 2.129 |
| C X | coding1 | 39.629 | 39.629 | 2218.076 | 1993.479 | 222.124 | 224.523 | 0.000 | 0.000 | 25.879 | 0.862 |
| C X | prose1 | 39.697 | 39.697 | 2187.273 | 1990.092 | 194.795 | 197.118 | 0.000 | 0.000 | 25.188 | 0.799 |
| C X | coding2 | 64.377 | 33.749 | 2678.898 | 2454.299 | 221.973 | 334.342 | 219.735 | 0.000 | 28.290 | 1.424 |
| C X | prose2 | 58.568 | 29.509 | 2895.869 | 2697.705 | 193.634 | 293.300 | 192.042 | 0.000 | 32.176 | 1.204 |
| C hold | prose2 | 60.291 | 32.437 | 2760.093 | 2621.302 | 142.893 | 219.632 | 145.285 | 5.498 | 50.751 | — |
| D | coding1 | 97.423 | 97.423 | 1039.992 | 810.914 | 227.287 | 229.598 | 0.000 | 4.700 | 49.472 | 1.969 |
| D | prose1 | 52.659 | 52.659 | 1702.003 | 1500.231 | 199.758 | 202.144 | 0.000 | 4.562 | 38.303 | 1.419 |
| D | coding2 | 120.592 | 64.592 | 1545.961 | 1315.854 | 225.821 | 342.370 | 224.442 | 5.479 | 63.708 | 2.680 |
| D | prose2 | 68.301 | 35.650 | 2514.734 | 2313.305 | 198.745 | 300.701 | 197.440 | 5.466 | 44.782 | 1.841 |
| D X | coding1 | 39.631 | 39.631 | 2218.723 | 1993.398 | 222.519 | 224.785 | 0.000 | 0.000 | 25.773 | 0.862 |
| D X | prose1 | 39.653 | 39.653 | 2189.387 | 1992.269 | 194.580 | 197.118 | 0.000 | 0.000 | 25.223 | 0.798 |
| D X | coding2 | 64.277 | 32.748 | 2682.345 | 2458.120 | 221.297 | 334.410 | 220.153 | 0.000 | 28.593 | 1.422 |
| D X | prose2 | 58.541 | 29.646 | 2896.086 | 2698.978 | 194.007 | 292.976 | 192.644 | 0.000 | 32.073 | 1.204 |
| D hold | prose2 | 62.606 | 33.897 | 2658.457 | 2523.751 | 143.508 | 219.942 | 143.774 | 5.439 | 44.863 | — |
| A2 | coding1 | 97.882 | 97.882 | 1036.097 | 807.090 | 227.248 | 228.857 | 0.000 | 4.668 | 49.526 | 1.997 |
| A2 | prose1 | 49.035 | 49.035 | 1813.016 | 1611.130 | 199.683 | 201.506 | 0.000 | 4.546 | 37.637 | 1.344 |
| A2 | coding2 | 128.472 | 67.921 | 1459.660 | 1229.843 | 225.905 | 342.452 | 224.397 | 6.489 | 57.678 | 2.821 |
| A2 | prose2 | 67.751 | 36.550 | 2533.634 | 2332.130 | 198.742 | 299.493 | 196.614 | 5.503 | 47.488 | 1.969 |
| A2 X | coding1 | 39.687 | 39.687 | 2214.753 | 1990.581 | 221.981 | 223.638 | 0.000 | 0.000 | 25.928 | 0.864 |
| A2 X | prose1 | 39.678 | 39.678 | 2187.488 | 1991.039 | 194.737 | 196.371 | 0.000 | 0.000 | 25.211 | 0.799 |
| A2 X | coding2 | 64.342 | 32.214 | 2680.280 | 2455.639 | 220.727 | 334.082 | 220.392 | 0.000 | 28.767 | 1.423 |
| A2 X | prose2 | 58.530 | 30.169 | 2895.919 | 2699.455 | 194.248 | 292.704 | 192.735 | 0.000 | 31.856 | 1.204 |
| A2 hold | prose2 | 61.900 | 32.846 | 2692.448 | 2552.507 | 142.913 | 219.221 | 142.494 | 5.482 | 46.534 | — |
| A X hold | prose2 | 56.409 | 29.036 | 2931.031 | 2801.025 | 136.053 | 209.481 | 136.997 | 0.000 | 33.651 | — |
| D2 | coding1 | 97.661 | 97.661 | 1038.591 | 808.922 | 227.252 | 229.262 | 0.000 | 4.709 | 49.457 | 1.966 |
| D2 | prose1 | 50.784 | 50.784 | 1760.388 | 1558.442 | 199.458 | 201.854 | 0.000 | 4.530 | 38.563 | 1.418 |
| D2 | coding2 | 127.938 | 65.253 | 1466.435 | 1234.977 | 226.510 | 342.645 | 225.159 | 5.622 | 60.398 | 2.809 |
| D2 | prose2 | 67.211 | 35.551 | 2554.139 | 2351.862 | 198.550 | 300.491 | 196.954 | 5.468 | 44.968 | 1.838 |
| D2 hold | prose2 | 61.881 | 34.971 | 2687.655 | 2553.915 | 140.756 | 219.037 | 139.664 | 5.448 | 44.621 | — |

## Draft economics

Pass includes model, vocabulary, Markov selection and confidence. Accepted per draft second counts verified draft tokens divided by that client-attributed pass time, not total decode throughput. First misses/pass includes zero-width decisions in the denominator; see the reached-position table for conditional misses. Committed counts include the verifier’s own token and may include a final budget-limited row.

| Arm | Cell | Passes | Rounds | Accepted | Drafted | Acceptance % | First rejects | First miss % | Commit/round | Accepted/draft s | Wall decode ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | coding1 | 90 | 90 | 384 | 417 | 92.086 | 3 | 3.330 | 5.267 | 909.000 | 10.194 |
| A | prose1 | 232 | 232 | 244 | 419 | 58.234 | 76 | 32.760 | 2.052 | 229.200 | 20.348 |
| A | coding2 | 193 | 193 | 755 | 819 | 92.186 | 12 | 6.220 | 4.912 | 715.040 | 7.736 |
| A | prose2 | 472 | 472 | 485 | 913 | 53.122 | 151 | 31.990 | 2.028 | 185.180 | 14.716 |
| A hold | prose2 | 513 | 513 | 439 | 805 | 54.534 | 164 | 31.970 | 1.856 | 154.470 | 16.221 |
| B | coding1 | 90 | 90 | 384 | 422 | 90.995 | 5 | 5.560 | 5.267 | 866.240 | 10.932 |
| B | prose1 | 232 | 232 | 245 | 441 | 55.556 | 71 | 30.600 | 2.056 | 227.460 | 22.285 |
| B | coding2 | 192 | 192 | 756 | 816 | 92.647 | 12 | 6.250 | 4.938 | 727.410 | 8.047 |
| B | prose2 | 479 | 479 | 475 | 912 | 52.083 | 152 | 31.730 | 1.992 | 173.470 | 16.540 |
| B hold | prose2 | 506 | 506 | 446 | 863 | 51.680 | 170 | 33.600 | 1.881 | 138.540 | 16.500 |
| C | coding1 | 90 | 90 | 384 | 419 | 91.647 | 4 | 4.440 | 5.267 | 911.820 | 10.235 |
| C | prose1 | 232 | 232 | 244 | 421 | 57.957 | 76 | 32.760 | 2.052 | 231.090 | 20.417 |
| C | coding2 | 207 | 207 | 746 | 815 | 91.534 | 10 | 4.830 | 4.604 | 650.820 | 8.466 |
| C | prose2 | 446 | 446 | 508 | 1166 | 43.568 | 132 | 29.600 | 2.139 | 205.120 | 15.111 |
| C hold | prose2 | 490 | 490 | 462 | 972 | 47.531 | 165 | 33.670 | 1.943 | 171.490 | 16.586 |
| D | coding1 | 92 | 92 | 382 | 420 | 90.952 | 4 | 4.350 | 5.152 | 883.520 | 10.265 |
| D | prose1 | 215 | 215 | 261 | 464 | 56.250 | 57 | 26.510 | 2.214 | 266.110 | 18.990 |
| D | coding2 | 191 | 191 | 757 | 819 | 92.430 | 10 | 5.240 | 4.963 | 723.350 | 8.292 |
| D | prose2 | 504 | 504 | 452 | 780 | 57.949 | 170 | 33.730 | 1.897 | 164.070 | 14.641 |
| D hold | prose2 | 534 | 534 | 418 | 706 | 59.207 | 187 | 35.020 | 1.783 | 143.910 | 15.973 |
| A2 | coding1 | 90 | 90 | 384 | 419 | 91.647 | 5 | 5.560 | 5.267 | 913.930 | 10.216 |
| A2 | prose1 | 232 | 232 | 244 | 425 | 57.412 | 76 | 32.760 | 2.052 | 231.340 | 20.394 |
| A2 | coding2 | 192 | 192 | 756 | 816 | 92.647 | 12 | 6.250 | 4.938 | 606.770 | 7.784 |
| A2 | prose2 | 474 | 474 | 484 | 912 | 53.070 | 152 | 32.070 | 2.021 | 185.550 | 14.760 |
| A2 hold | prose2 | 512 | 512 | 440 | 805 | 54.658 | 163 | 31.840 | 1.859 | 156.770 | 16.155 |
| D2 | coding1 | 92 | 92 | 382 | 420 | 90.952 | 4 | 4.350 | 5.152 | 881.820 | 10.240 |
| D2 | prose1 | 215 | 215 | 261 | 466 | 56.009 | 57 | 26.510 | 2.214 | 267.990 | 19.691 |
| D2 | coding2 | 194 | 194 | 754 | 818 | 92.176 | 12 | 6.190 | 4.887 | 691.310 | 7.816 |
| D2 | prose2 | 504 | 504 | 452 | 784 | 57.653 | 171 | 33.930 | 1.897 | 164.010 | 14.879 |
| D2 hold | prose2 | 534 | 534 | 418 | 702 | 59.544 | 185 | 34.640 | 1.783 | 143.670 | 16.160 |

### Calibration check

Brier = mean squared probability error (lower is better). Only reached positions contribute, including the first miss. No penalty for an untested suffix. Predictions use only the request’s prior observations; each band tracks hits minus expected hits and Bernoulli information. Logit shift = residual / (1 + information), clipped to ±1.5; split at logit 1. No cross-request model state.

| Arm | Cell | Raw Brier | Corrected Brier |
|---|---:|---:|---:|
| B | coding1 | 0.039 | 0.040 |
| B | prose1 | 0.176 | 0.187 |
| B | coding2 | 0.028 | 0.028 |
| B | prose2 | 0.179 | 0.188 |
| B hold | prose2 | 0.180 | 0.190 |

| Arm | Cell | Depth | Reached | Hits | Raw % | Observed % | Verify ms on reached rounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | coding1 | 1 | 90 | 85 | 96.866 | 94.444 | 53.465 |
| B | coding1 | 2 | 85 | 84 | 97.098 | 98.824 | 53.519 |
| B | coding1 | 3 | 77 | 77 | 93.216 | 100.000 | 54.595 |
| B | coding1 | 4 | 75 | 75 | 90.477 | 100.000 | 54.896 |
| B | coding1 | 5 | 72 | 63 | 82.964 | 87.500 | 54.702 |
| B | prose1 | 1 | 228 | 157 | 64.633 | 68.860 | 41.260 |
| B | prose1 | 2 | 108 | 70 | 61.479 | 64.815 | 44.929 |
| B | prose1 | 3 | 24 | 15 | 57.400 | 62.500 | 52.161 |
| B | prose1 | 4 | 7 | 3 | 59.386 | 42.857 | 56.889 |
| B | coding2 | 1 | 192 | 180 | 94.620 | 93.750 | 59.654 |
| B | coding2 | 2 | 180 | 180 | 94.216 | 100.000 | 59.387 |
| B | coding2 | 3 | 154 | 154 | 92.540 | 100.000 | 62.400 |
| B | coding2 | 4 | 132 | 132 | 96.629 | 100.000 | 64.619 |
| B | coding2 | 5 | 110 | 110 | 88.317 | 100.000 | 65.046 |
| B | prose2 | 1 | 471 | 319 | 65.041 | 67.728 | 54.015 |
| B | prose2 | 2 | 254 | 126 | 53.751 | 49.606 | 54.765 |
| B | prose2 | 3 | 45 | 26 | 49.633 | 57.778 | 56.177 |
| B | prose2 | 4 | 3 | 3 | 44.167 | 100.000 | 48.435 |
| B | prose2 | 5 | 1 | 1 | 52.900 | 100.000 | 54.147 |
| B hold | prose2 | 1 | 472 | 302 | 58.912 | 63.983 | 48.769 |
| B hold | prose2 | 2 | 219 | 111 | 47.493 | 50.685 | 51.104 |
| B hold | prose2 | 3 | 45 | 25 | 61.218 | 55.556 | 53.701 |
| B hold | prose2 | 4 | 10 | 6 | 55.060 | 60.000 | 58.894 |
| B hold | prose2 | 5 | 2 | 2 | 95.800 | 100.000 | 69.667 |

## Delivered work, not just the acceptance ratio

The verifier may count a final predicted token beyond the 80-token budget. Excess = telemetry committed minus actual post-first output. Delivered/round = actual post-first tokens / verifier rounds. Useful/draft s = (actual post-first tokens − verifier rounds) / attributed proposer seconds. A separate end-to-end check includes the admission and completion tails. Totals below are across **stream-rounds**, not elapsed stopwatch seconds.

| Arm | Cell | Delivered/round | Excess | Useful/draft s | Draft share % | Σ draft ms | Σ verify ms | First skew ms | Last skew ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock D | coding1 | 5.326 | 0 | 838.665 | 8.748 | 459.063 | 4788.616 | 0.000 | 0.000 |
| Stock D | prose1 | 2.155 | 4 | 231.266 | 10.849 | 1098.304 | 9025.059 | 0.000 | 0.000 |
| Stock D | coding2 | 4.887 | 0 | 605.009 | 8.524 | 1246.263 | 13375.130 | 235.980 | 94.766 |
| Stock D | prose2 | 2.236 | 2 | 201.672 | 10.886 | 2598.279 | 21269.133 | 206.966 | 41.408 |
| A | coding1 | 5.267 | 0 | 908.996 | 8.674 | 422.444 | 4447.536 | 0.000 | 0.000 |
| A | prose1 | 2.043 | 2 | 227.324 | 11.249 | 1064.559 | 8399.077 | 0.000 | 0.000 |
| A | coding2 | 4.912 | 0 | 715.043 | 8.531 | 1055.880 | 11320.991 | 224.388 | 0.076 |
| A | prose2 | 2.008 | 9 | 181.747 | 10.459 | 2619.032 | 22422.433 | 198.646 | 76.643 |
| A hold | prose2 | 1.848 | 4 | 153.060 | 10.525 | 2842.032 | 24160.112 | 140.432 | 413.794 |
| B | coding1 | 5.267 | 0 | 866.236 | 8.435 | 443.297 | 4811.870 | 0.000 | 0.000 |
| B | prose1 | 2.043 | 3 | 224.671 | 10.166 | 1077.130 | 9518.784 | 0.000 | 0.000 |
| B | coding2 | 4.938 | 0 | 727.412 | 8.319 | 1039.301 | 11453.625 | 241.788 | 0.140 |
| B | prose2 | 1.979 | 6 | 171.278 | 9.628 | 2738.244 | 25703.618 | 204.360 | 91.234 |
| B hold | prose2 | 1.874 | 4 | 137.296 | 11.771 | 3219.332 | 24129.854 | 147.533 | 512.995 |
| C | coding1 | 5.267 | 0 | 911.817 | 8.153 | 421.137 | 4744.482 | 0.000 | 0.000 |
| C | prose1 | 2.043 | 2 | 229.198 | 11.207 | 1055.857 | 8365.766 | 0.000 | 0.000 |
| C | coding2 | 4.580 | 5 | 646.460 | 8.577 | 1146.242 | 12217.699 | 224.023 | 33.011 |
| C | prose2 | 2.126 | 6 | 202.700 | 9.507 | 2476.564 | 23572.438 | 197.353 | 36.707 |
| C hold | prose2 | 1.935 | 4 | 170.001 | 9.775 | 2694.095 | 24867.865 | 145.285 | 325.953 |
| D | coding1 | 5.152 | 0 | 883.519 | 8.675 | 432.362 | 4551.423 | 0.000 | 0.000 |
| D | prose1 | 2.205 | 2 | 264.075 | 10.642 | 980.783 | 8235.150 | 0.000 | 0.000 |
| D | coding2 | 4.963 | 0 | 723.350 | 7.919 | 1046.520 | 12168.215 | 224.442 | 0.092 |
| D | prose2 | 1.881 | 8 | 161.167 | 10.878 | 2754.901 | 22569.954 | 197.440 | 76.489 |
| D hold | prose2 | 1.775 | 4 | 142.537 | 10.813 | 2904.519 | 23956.885 | 143.774 | 378.144 |
| A2 | coding1 | 5.267 | 0 | 913.933 | 8.614 | 420.162 | 4457.374 | 0.000 | 0.000 |
| A2 | prose1 | 2.043 | 2 | 229.440 | 10.778 | 1054.744 | 8731.714 | 0.000 | 0.000 |
| A2 | coding2 | 4.938 | 0 | 606.771 | 10.113 | 1245.940 | 11074.201 | 224.397 | 0.099 |
| A2 | prose2 | 2.000 | 10 | 181.721 | 10.385 | 2608.396 | 22509.155 | 196.614 | 75.909 |
| A2 hold | prose2 | 1.852 | 4 | 155.341 | 10.539 | 2806.734 | 23825.439 | 142.494 | 413.650 |
| D2 | coding1 | 5.152 | 0 | 881.822 | 8.693 | 433.194 | 4550.070 | 0.000 | 0.000 |
| D2 | prose1 | 2.205 | 2 | 265.937 | 10.512 | 973.916 | 8291.081 | 0.000 | 0.000 |
| D2 | coding2 | 4.887 | 0 | 691.309 | 8.516 | 1090.685 | 11717.119 | 225.159 | 0.137 |
| D2 | prose2 | 1.881 | 8 | 161.111 | 10.841 | 2755.867 | 22664.134 | 196.954 | 74.653 |
| D2 hold | prose2 | 1.775 | 4 | 142.294 | 10.882 | 2909.459 | 23827.806 | 139.664 | 376.996 |

### C2 prose target budget

Estimate using control A’s 53.05 ms weighted cycle. The optimistic columns assume full overlap and zero admission gaps. The last column subtracts the 198.65 ms median second-client first-token delay from the aggregate time budget and assumes perfectly balanced completion. These are planning estimates, not measured gains.

| Target | tok/s | 158-token wall ms | Max cycle ms at A yield, ideal | Yield needed, ideal | Yield needed with admission |
|---|---:|---:|---:|---:|---:|
| Parity | 72.927 | 2166.550 | 55.082 | 1.935 | 2.130 |
| +20% | 87.512 | 1805.458 | 45.901 | 2.321 | 2.608 |
| +30% | 94.805 | 1666.577 | 42.371 | 2.515 | 2.855 |

## Environment and transport

Head Strix4 (kernel 7.3.8-300.fc45) and worker Strix3 (7.3.4-300.fc45); CPU powersave, GPU auto. Counters are **host-wide** deltas over instrumented batch windows including warmup, summed over ranks. They are neither model-specific errors nor proof of zero fabric contention. Available memory and GTT extrema use the two ranks’ sampled values. No NIC counters for holdouts. Host swap-out can occur even though the head service has MemorySwapMax=0.

| Arm | Min available GiB | Peak GTT GiB | Seq errors | Retrans | ACK timeout | ECN | CNP | TX pause | RX pause | Swap out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 11.312 | 105.041 | 8 | 0 | 0 | 0 | 16 | 0 | 0 | 183 |
| A X | 8.689 | 105.042 | 6 | 0 | 0 | 0 | 12 | 0 | 0 | 2 |
| B | 11.333 | 105.041 | 10 | 0 | 0 | 0 | 20 | 0 | 0 | 2182 |
| B X | 11.279 | 105.042 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | 11.243 | 105.041 | 8 | 0 | 0 | 0 | 16 | 0 | 0 | 0 |
| C X | 11.291 | 105.042 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D | 11.294 | 105.042 | 2 | 0 | 0 | 0 | 4 | 0 | 0 | 0 |
| D X | 11.261 | 105.043 | 3 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| A2 | 11.361 | 105.040 | 7 | 0 | 0 | 0 | 14 | 0 | 0 | 10 |
| A2 X | 11.294 | 105.042 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| D2 | 11.264 | 105.043 | 3 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |

## Physical verify timings

One sample per physical verification step on rank 0. 2x6 means two active streams and six total rows, not width six per stream. Same short DSpark phase for A–D (39 requests each, including the 24-token warmups; no held-out or X steps). Weighted step counts reconcile exactly to per-request round counts. No interpolation across missing widths. A width may serve very different prefixes and expert sets. A2 and D2 have no separate physical trace.

| Arm | Streams × rows | Steps | P50 ms | Mean ms | SD ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| A | 1x2 | 101 | 32.387 | 32.690 | 1.253 | 35.720 |
| A | 1x3 | 119 | 36.874 | 37.177 | 1.506 | 41.028 |
| A | 1x4 | 17 | 41.166 | 41.945 | 2.822 | 52.503 |
| A | 1x5 | 18 | 45.584 | 45.961 | 1.823 | 50.911 |
| A | 1x6 | 83 | 51.123 | 51.124 | 2.154 | 53.813 |
| A | 2x2 | 2 | 28.395 | 28.395 | 0.021 | 28.417 |
| A | 2x4 | 9 | 40.575 | 39.267 | 2.368 | 41.149 |
| A | 2x5 | 18 | 45.197 | 45.451 | 0.795 | 46.943 |
| A | 2x6 | 207 | 48.334 | 47.739 | 3.823 | 52.787 |
| A | 2x7 | 7 | 49.500 | 51.476 | 3.053 | 57.919 |
| A | 2x8 | 15 | 50.075 | 49.288 | 2.580 | 55.161 |
| A | 2x9 | 1 | 68.729 | 68.729 | 0.000 | 68.729 |
| A | 2x10 | 13 | 56.699 | 57.035 | 2.411 | 64.215 |
| A | 2x12 | 61 | 63.061 | 64.563 | 4.807 | 76.264 |
| B | 1x1 | 4 | 26.492 | 27.845 | 3.162 | 33.077 |
| B | 1x2 | 94 | 33.926 | 35.677 | 5.131 | 49.509 |
| B | 1x3 | 112 | 39.300 | 41.807 | 6.945 | 57.855 |
| B | 1x4 | 30 | 47.497 | 49.326 | 8.797 | 64.934 |
| B | 1x5 | 16 | 49.545 | 53.096 | 8.595 | 71.877 |
| B | 1x6 | 88 | 52.379 | 54.911 | 6.751 | 70.653 |
| B | 2x2 | 2 | 28.719 | 28.719 | 0.351 | 29.070 |
| B | 2x3 | 4 | 36.843 | 36.867 | 0.061 | 36.966 |
| B | 2x4 | 10 | 42.079 | 43.939 | 5.305 | 55.622 |
| B | 2x5 | 19 | 47.204 | 50.010 | 7.640 | 74.001 |
| B | 2x6 | 200 | 51.035 | 54.228 | 22.065 | 71.087 |
| B | 2x7 | 9 | 58.936 | 59.841 | 6.669 | 75.383 |
| B | 2x8 | 15 | 50.358 | 52.058 | 6.165 | 66.613 |
| B | 2x10 | 11 | 57.300 | 62.480 | 7.487 | 80.049 |
| B | 2x12 | 63 | 62.843 | 64.877 | 5.608 | 78.019 |
| C | 1x2 | 108 | 32.266 | 32.627 | 1.374 | 35.922 |
| C | 1x3 | 113 | 36.537 | 36.921 | 1.481 | 40.729 |
| C | 1x4 | 20 | 41.402 | 41.948 | 2.620 | 43.520 |
| C | 1x5 | 22 | 45.804 | 46.215 | 2.533 | 51.382 |
| C | 1x6 | 83 | 51.170 | 56.192 | 35.051 | 54.497 |
| C | 2x2 | 2 | 28.467 | 28.467 | 0.044 | 28.512 |
| C | 2x3 | 2 | 38.262 | 38.262 | 0.013 | 38.275 |
| C | 2x4 | 5 | 41.108 | 40.034 | 2.177 | 41.244 |
| C | 2x5 | 12 | 45.807 | 45.629 | 0.753 | 46.698 |
| C | 2x6 | 26 | 46.404 | 45.025 | 3.488 | 50.657 |
| C | 2x7 | 38 | 53.066 | 53.364 | 1.987 | 57.532 |
| C | 2x8 | 183 | 55.587 | 54.923 | 4.462 | 61.719 |
| C | 2x10 | 1 | 61.006 | 61.006 | 0.000 | 61.006 |
| C | 2x11 | 8 | 66.002 | 65.283 | 2.560 | 69.402 |
| C | 2x12 | 46 | 63.361 | 69.560 | 28.430 | 68.351 |
| D | 1x2 | 88 | 32.248 | 32.568 | 1.490 | 35.322 |
| D | 1x3 | 36 | 37.482 | 37.461 | 1.425 | 40.208 |
| D | 1x4 | 112 | 40.745 | 42.833 | 17.372 | 44.584 |
| D | 1x5 | 21 | 45.334 | 45.539 | 2.094 | 47.720 |
| D | 1x6 | 69 | 51.409 | 51.629 | 1.668 | 55.515 |
| D | 2x4 | 61 | 40.446 | 39.543 | 2.919 | 42.413 |
| D | 2x5 | 119 | 45.254 | 45.272 | 1.942 | 48.293 |
| D | 2x6 | 65 | 48.978 | 47.312 | 4.117 | 52.138 |
| D | 2x7 | 10 | 52.674 | 53.325 | 4.386 | 59.633 |
| D | 2x8 | 16 | 47.037 | 73.807 | 69.494 | 309.683 |
| D | 2x9 | 2 | 64.918 | 64.918 | 1.445 | 66.363 |
| D | 2x10 | 12 | 57.623 | 58.025 | 3.052 | 66.801 |
| D | 2x11 | 2 | 68.587 | 68.587 | 1.042 | 69.629 |
| D | 2x12 | 60 | 63.035 | 64.922 | 5.503 | 76.784 |

## Per-stream window times

Width zero denotes a draft pass; positive widths include the pending token. Mean and population SD in ms, pooled from server moments for measured requests only. A single stream’s width does not specify the other stream’s work.

| Arm | Cell | Width | n | Mean ms | SD ms |
|---|---:|---:|---:|---:|---:|
| A | coding1 | 0 | 90 | 4.694 | 0.190 |
| A | coding1 | 3 | 9 | 37.383 | 0.894 |
| A | coding1 | 4 | 1 | 39.077 | 0.000 |
| A | coding1 | 5 | 4 | 44.672 | 1.066 |
| A | coding1 | 6 | 76 | 51.228 | 2.029 |
| A | coding2 | 0 | 193 | 5.471 | 0.298 |
| A | coding2 | 3 | 26 | 41.633 | 5.523 |
| A | coding2 | 4 | 22 | 48.421 | 1.659 |
| A | coding2 | 5 | 24 | 56.794 | 2.349 |
| A | coding2 | 6 | 121 | 64.547 | 4.824 |
| A | prose1 | 0 | 232 | 4.589 | 0.369 |
| A | prose1 | 2 | 97 | 32.624 | 1.193 |
| A | prose1 | 3 | 103 | 37.009 | 1.291 |
| A | prose1 | 4 | 16 | 42.129 | 2.813 |
| A | prose1 | 5 | 12 | 46.169 | 1.903 |
| A | prose1 | 6 | 4 | 48.626 | 0.271 |
| A | prose2 | 0 | 472 | 5.549 | 0.308 |
| A | prose2 | 1 | 4 | 28.401 | 0.000 |
| A | prose2 | 2 | 111 | 46.647 | 4.442 |
| A | prose2 | 3 | 271 | 47.519 | 4.027 |
| A | prose2 | 4 | 84 | 49.510 | 2.336 |
| A | prose2 | 5 | 2 | 47.333 | 0.656 |
| A X | coding1 | 1 | 474 | 25.301 | 0.696 |
| A X | coding2 | 1 | 948 | 28.553 | 1.961 |
| A X | prose1 | 1 | 474 | 25.348 | 0.841 |
| A X | prose2 | 1 | 948 | 32.275 | 2.163 |
| A hold | prose2 | 0 | 513 | 5.540 | 0.577 |
| A hold | prose2 | 1 | 52 | 36.547 | 9.367 |
| A hold | prose2 | 2 | 193 | 44.355 | 7.294 |
| A hold | prose2 | 3 | 204 | 50.383 | 4.614 |
| A hold | prose2 | 4 | 56 | 52.453 | 2.034 |
| A hold | prose2 | 5 | 4 | 56.525 | 4.841 |
| A hold | prose2 | 6 | 4 | 64.383 | 4.457 |
| B | coding1 | 0 | 90 | 4.926 | 2.209 |
| B | coding1 | 3 | 7 | 41.772 | 8.150 |
| B | coding1 | 4 | 2 | 43.293 | 4.134 |
| B | coding1 | 5 | 3 | 59.559 | 10.389 |
| B | coding1 | 6 | 78 | 54.541 | 6.641 |
| B | coding2 | 0 | 192 | 5.413 | 0.218 |
| B | coding2 | 3 | 26 | 41.542 | 1.789 |
| B | coding2 | 4 | 22 | 49.087 | 2.219 |
| B | coding2 | 5 | 22 | 62.483 | 7.487 |
| B | coding2 | 6 | 122 | 64.910 | 5.706 |
| B | prose1 | 0 | 232 | 4.643 | 1.397 |
| B | prose1 | 1 | 4 | 27.849 | 3.165 |
| B | prose1 | 2 | 82 | 35.429 | 4.955 |
| B | prose1 | 3 | 102 | 41.824 | 6.933 |
| B | prose1 | 4 | 27 | 48.681 | 7.013 |
| B | prose1 | 5 | 11 | 52.706 | 7.469 |
| B | prose1 | 6 | 6 | 57.012 | 6.756 |
| B | prose2 | 0 | 479 | 5.717 | 1.523 |
| B | prose2 | 1 | 8 | 32.796 | 4.082 |
| B | prose2 | 2 | 115 | 50.916 | 9.645 |
| B | prose2 | 3 | 275 | 54.481 | 25.931 |
| B | prose2 | 4 | 78 | 57.157 | 7.467 |
| B | prose2 | 5 | 2 | 45.579 | 1.495 |
| B | prose2 | 6 | 1 | 54.147 | 0.162 |
| B X | coding1 | 1 | 474 | 25.211 | 0.646 |
| B X | coding2 | 1 | 948 | 28.861 | 8.962 |
| B X | prose1 | 1 | 474 | 26.206 | 16.693 |
| B X | prose2 | 1 | 948 | 32.116 | 2.054 |
| B hold | prose2 | 0 | 506 | 6.362 | 14.455 |
| B hold | prose2 | 1 | 34 | 32.675 | 9.132 |
| B hold | prose2 | 2 | 164 | 44.615 | 7.290 |
| B hold | prose2 | 3 | 241 | 50.373 | 5.589 |
| B hold | prose2 | 4 | 53 | 51.891 | 2.626 |
| B hold | prose2 | 5 | 12 | 56.044 | 2.927 |
| B hold | prose2 | 6 | 2 | 69.667 | 2.485 |
| C | coding1 | 0 | 90 | 4.679 | 0.237 |
| C | coding1 | 3 | 8 | 37.884 | 1.940 |
| C | coding1 | 4 | 1 | 39.127 | 0.144 |
| C | coding1 | 5 | 5 | 45.161 | 1.233 |
| C | coding1 | 6 | 76 | 54.954 | 33.141 |
| C | coding2 | 0 | 207 | 5.537 | 0.512 |
| C | coding2 | 2 | 5 | 33.909 | 1.280 |
| C | coding2 | 3 | 13 | 50.940 | 3.991 |
| C | coding2 | 4 | 70 | 50.540 | 4.110 |
| C | coding2 | 5 | 21 | 58.225 | 6.291 |
| C | coding2 | 6 | 98 | 67.606 | 25.102 |
| C | prose1 | 0 | 232 | 4.551 | 0.377 |
| C | prose1 | 2 | 96 | 32.388 | 0.965 |
| C | prose1 | 3 | 103 | 36.829 | 1.400 |
| C | prose1 | 4 | 17 | 42.010 | 2.741 |
| C | prose1 | 5 | 12 | 46.221 | 1.883 |
| C | prose1 | 6 | 4 | 48.573 | 0.180 |
| C | prose2 | 0 | 446 | 5.553 | 0.419 |
| C | prose2 | 1 | 6 | 31.735 | 4.618 |
| C | prose2 | 2 | 32 | 42.784 | 5.664 |
| C | prose2 | 3 | 142 | 51.295 | 6.481 |
| C | prose2 | 4 | 214 | 54.942 | 3.935 |
| C | prose2 | 5 | 52 | 57.143 | 4.264 |
| C X | coding1 | 1 | 474 | 25.879 | 14.508 |
| C X | coding2 | 1 | 948 | 28.290 | 0.709 |
| C X | prose1 | 1 | 474 | 25.188 | 0.485 |
| C X | prose2 | 1 | 948 | 32.176 | 6.719 |
| C hold | prose2 | 0 | 490 | 5.498 | 0.479 |
| C hold | prose2 | 1 | 35 | 31.436 | 5.530 |
| C hold | prose2 | 2 | 138 | 43.942 | 14.630 |
| C hold | prose2 | 3 | 161 | 52.916 | 6.789 |
| C hold | prose2 | 4 | 116 | 57.937 | 4.096 |
| C hold | prose2 | 5 | 36 | 61.312 | 3.751 |
| C hold | prose2 | 6 | 4 | 64.083 | 1.233 |
| D | coding1 | 0 | 92 | 4.700 | 0.198 |
| D | coding1 | 3 | 6 | 38.678 | 2.106 |
| D | coding1 | 4 | 4 | 44.290 | 2.095 |
| D | coding1 | 5 | 14 | 45.386 | 1.299 |
| D | coding1 | 6 | 68 | 51.570 | 1.600 |
| D | coding2 | 0 | 191 | 5.479 | 0.298 |
| D | coding2 | 2 | 1 | 39.434 | 0.000 |
| D | coding2 | 3 | 20 | 43.015 | 6.137 |
| D | coding2 | 4 | 24 | 82.030 | 78.631 |
| D | coding2 | 5 | 24 | 57.998 | 3.694 |
| D | coding2 | 6 | 122 | 64.818 | 5.267 |
| D | prose1 | 0 | 215 | 4.562 | 0.439 |
| D | prose1 | 2 | 80 | 32.387 | 1.124 |
| D | prose1 | 3 | 25 | 37.052 | 1.013 |
| D | prose1 | 4 | 106 | 42.840 | 17.845 |
| D | prose1 | 5 | 4 | 44.197 | 1.127 |
| D | prose2 | 0 | 504 | 5.466 | 0.284 |
| D | prose2 | 1 | 6 | 43.644 | 2.081 |
| D | prose2 | 2 | 260 | 42.941 | 4.470 |
| D | prose2 | 3 | 194 | 46.057 | 3.686 |
| D | prose2 | 4 | 44 | 50.193 | 3.950 |
| D X | coding1 | 1 | 474 | 25.773 | 9.493 |
| D X | coding2 | 1 | 948 | 28.593 | 6.396 |
| D X | prose1 | 1 | 474 | 25.223 | 0.643 |
| D X | prose2 | 1 | 948 | 32.073 | 3.893 |
| D hold | prose2 | 0 | 534 | 5.439 | 0.393 |
| D hold | prose2 | 1 | 37 | 35.956 | 8.948 |
| D hold | prose2 | 2 | 328 | 43.971 | 4.834 |
| D hold | prose2 | 3 | 137 | 47.801 | 4.539 |
| D hold | prose2 | 4 | 26 | 49.855 | 3.729 |
| D hold | prose2 | 5 | 4 | 56.088 | 0.260 |
| D hold | prose2 | 6 | 2 | 67.459 | 0.000 |
| A2 | coding1 | 0 | 90 | 4.668 | 0.204 |
| A2 | coding1 | 3 | 7 | 38.155 | 1.486 |
| A2 | coding1 | 4 | 5 | 39.238 | 0.130 |
| A2 | coding1 | 6 | 78 | 51.206 | 1.993 |
| A2 | coding2 | 0 | 192 | 6.489 | 10.395 |
| A2 | coding2 | 3 | 24 | 41.369 | 1.042 |
| A2 | coding2 | 4 | 24 | 46.893 | 0.143 |
| A2 | coding2 | 5 | 24 | 58.797 | 2.790 |
| A2 | coding2 | 6 | 120 | 62.873 | 1.624 |
| A2 | prose1 | 0 | 232 | 4.546 | 0.248 |
| A2 | prose1 | 2 | 94 | 35.191 | 27.055 |
| A2 | prose1 | 3 | 105 | 37.775 | 11.214 |
| A2 | prose1 | 4 | 16 | 41.077 | 0.878 |
| A2 | prose1 | 5 | 12 | 46.502 | 2.305 |
| A2 | prose1 | 6 | 5 | 48.433 | 0.000 |
| A2 | prose2 | 0 | 474 | 5.503 | 0.388 |
| A2 | prose2 | 1 | 4 | 28.434 | 0.110 |
| A2 | prose2 | 2 | 112 | 46.777 | 4.748 |
| A2 | prose2 | 3 | 274 | 47.446 | 4.084 |
| A2 | prose2 | 4 | 84 | 49.479 | 2.404 |
| A2 X | coding1 | 1 | 474 | 25.928 | 11.677 |
| A2 X | coding2 | 1 | 948 | 28.767 | 7.526 |
| A2 X | prose1 | 1 | 474 | 25.211 | 0.678 |
| A2 X | prose2 | 1 | 948 | 31.856 | 1.757 |
| A2 hold | prose2 | 0 | 512 | 5.482 | 0.453 |
| A2 hold | prose2 | 1 | 53 | 35.343 | 7.761 |
| A2 hold | prose2 | 2 | 193 | 44.028 | 7.019 |
| A2 hold | prose2 | 3 | 198 | 49.770 | 4.679 |
| A2 hold | prose2 | 4 | 60 | 51.932 | 2.243 |
| A2 hold | prose2 | 5 | 4 | 55.962 | 5.461 |
| A2 hold | prose2 | 6 | 4 | 65.170 | 5.519 |
| A X hold | prose2 | 1 | 948 | 33.651 | 1.444 |
| D2 | coding1 | 0 | 92 | 4.709 | 0.217 |
| D2 | coding1 | 3 | 6 | 37.754 | 0.258 |
| D2 | coding1 | 4 | 4 | 43.414 | 0.666 |
| D2 | coding1 | 5 | 14 | 45.514 | 1.437 |
| D2 | coding1 | 6 | 68 | 51.657 | 1.727 |
| D2 | coding2 | 0 | 194 | 5.622 | 0.696 |
| D2 | coding2 | 2 | 2 | 39.423 | 0.000 |
| D2 | coding2 | 3 | 22 | 43.894 | 7.495 |
| D2 | coding2 | 4 | 28 | 51.254 | 5.685 |
| D2 | coding2 | 5 | 22 | 56.719 | 1.589 |
| D2 | coding2 | 6 | 120 | 66.581 | 6.238 |
| D2 | prose1 | 0 | 215 | 4.530 | 0.143 |
| D2 | prose1 | 2 | 77 | 33.745 | 14.143 |
| D2 | prose1 | 3 | 29 | 37.318 | 1.671 |
| D2 | prose1 | 4 | 105 | 42.226 | 13.135 |
| D2 | prose1 | 5 | 4 | 44.188 | 1.125 |
| D2 | prose2 | 0 | 504 | 5.468 | 0.341 |
| D2 | prose2 | 1 | 6 | 43.669 | 2.129 |
| D2 | prose2 | 2 | 256 | 43.420 | 8.044 |
| D2 | prose2 | 3 | 198 | 46.000 | 3.403 |
| D2 | prose2 | 4 | 44 | 49.513 | 2.918 |
| D2 hold | prose2 | 0 | 534 | 5.448 | 0.401 |
| D2 hold | prose2 | 1 | 39 | 38.063 | 12.850 |
| D2 hold | prose2 | 2 | 328 | 43.618 | 4.867 |
| D2 hold | prose2 | 3 | 135 | 47.274 | 4.285 |
| D2 hold | prose2 | 4 | 26 | 49.851 | 4.307 |
| D2 hold | prose2 | 5 | 4 | 55.998 | 0.252 |
| D2 hold | prose2 | 6 | 2 | 67.308 | 0.000 |

## Individual measured batches

Timings in ms. The two occurrences of a repetition use identical prompts in reversed run order. End skew is the absolute separation of client completions. A draft time of zero means bypass.

| Arm | Cell | Rep | tok/s | Wall | Decode | TTFT | Start skew | End skew | Draft | Verify | Hits | Offered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | coding1 | 0 | 96.960 | 1043.207 | 814.768 | 228.439 | 0.000 | 0.000 | 4.699 | 49.926 | 64 | 69 |
| A | prose1 | 0 | 47.996 | 1850.064 | 1645.987 | 204.077 | 0.000 | 0.000 | 4.564 | 36.690 | 40 | 72 |
| A | prose1 | 1 | 47.876 | 1851.930 | 1650.103 | 201.827 | 0.000 | 0.000 | 4.598 | 36.771 | 39 | 73 |
| A | coding1 | 1 | 98.203 | 1033.885 | 804.457 | 229.428 | 0.000 | 0.000 | 4.707 | 49.300 | 64 | 68 |
| A | coding1 | 2 | 99.302 | 1024.893 | 795.556 | 229.337 | 0.000 | 0.000 | 4.704 | 48.703 | 64 | 68 |
| A | prose1 | 2 | 53.662 | 1673.015 | 1472.190 | 200.825 | 0.000 | 0.000 | 4.711 | 36.306 | 43 | 65 |
| A | coding2 | 0 | 111.585 | 1645.743 | 1415.963 | 341.751 | 224.083 | 37.358 | 5.802 | 65.404 | 125 | 139 |
| A | prose2 | 0 | 69.961 | 2459.903 | 2258.402 | 299.733 | 196.604 | 78.326 | 5.566 | 46.336 | 82 | 152 |
| A | prose2 | 1 | 66.183 | 2590.591 | 2387.324 | 301.837 | 197.353 | 141.223 | 5.546 | 49.558 | 82 | 153 |
| A | coding2 | 1 | 128.904 | 1454.944 | 1225.716 | 342.030 | 225.734 | 0.056 | 5.403 | 57.381 | 126 | 136 |
| A | coding2 | 2 | 129.363 | 1456.465 | 1221.369 | 347.451 | 224.848 | 0.073 | 5.404 | 57.161 | 126 | 136 |
| A | prose2 | 2 | 67.821 | 2531.511 | 2329.647 | 300.295 | 196.999 | 0.102 | 5.579 | 47.834 | 79 | 152 |
| A | prose2 | 2 | 68.088 | 2522.514 | 2320.525 | 301.895 | 199.939 | 0.094 | 5.563 | 47.560 | 79 | 152 |
| A | coding2 | 2 | 129.236 | 1452.615 | 1222.573 | 342.069 | 224.278 | 0.078 | 5.415 | 57.261 | 126 | 136 |
| A | prose2 | 1 | 66.248 | 2585.783 | 2384.995 | 302.585 | 203.698 | 123.163 | 5.566 | 48.154 | 81 | 152 |
| A | coding2 | 1 | 129.285 | 1452.342 | 1222.105 | 342.027 | 223.716 | 0.056 | 5.404 | 57.304 | 126 | 136 |
| A | prose2 | 0 | 70.971 | 2428.263 | 2226.276 | 301.938 | 200.043 | 74.959 | 5.472 | 45.597 | 82 | 152 |
| A | coding2 | 0 | 129.385 | 1449.373 | 1221.166 | 340.379 | 224.499 | 0.127 | 5.387 | 57.225 | 126 | 136 |
| A | prose1 | 2 | 54.338 | 1655.286 | 1453.858 | 201.428 | 0.000 | 0.000 | 4.550 | 35.961 | 43 | 65 |
| A | coding1 | 2 | 96.866 | 1045.985 | 815.561 | 230.424 | 0.000 | 0.000 | 4.690 | 50.010 | 64 | 71 |
| A | prose1 | 1 | 49.059 | 1813.304 | 1610.321 | 202.983 | 0.000 | 0.000 | 4.566 | 35.789 | 39 | 73 |
| A | coding1 | 1 | 97.997 | 1034.486 | 806.144 | 228.342 | 0.000 | 0.000 | 4.676 | 49.429 | 64 | 71 |
| A | prose1 | 0 | 49.229 | 1806.675 | 1604.751 | 201.923 | 0.000 | 0.000 | 4.550 | 35.686 | 40 | 71 |
| A | coding1 | 0 | 98.498 | 1032.604 | 802.045 | 230.559 | 0.000 | 0.000 | 4.687 | 49.135 | 64 | 70 |
| A X | coding1 | 0 | 39.652 | 2215.544 | 1992.312 | 223.232 | 0.000 | 0.000 | 0.000 | 25.221 | 0 | 0 |
| A X | prose1 | 0 | 39.659 | 2188.735 | 1991.989 | 196.746 | 0.000 | 0.000 | 0.000 | 25.218 | 0 | 0 |
| A X | prose1 | 1 | 39.688 | 2190.141 | 1990.519 | 199.622 | 0.000 | 0.000 | 0.000 | 25.199 | 0 | 0 |
| A X | coding1 | 1 | 39.648 | 2215.362 | 1992.553 | 222.809 | 0.000 | 0.000 | 0.000 | 25.218 | 0 | 0 |
| A X | coding1 | 2 | 39.652 | 2215.793 | 1992.328 | 223.465 | 0.000 | 0.000 | 0.000 | 25.222 | 0 | 0 |
| A X | prose1 | 2 | 39.709 | 2186.285 | 1989.472 | 196.813 | 0.000 | 0.000 | 0.000 | 25.188 | 0 | 0 |
| A X | coding2 | 0 | 64.282 | 2681.435 | 2457.907 | 333.087 | 219.207 | 0.068 | 0.000 | 28.331 | 0 | 0 |
| A X | prose2 | 0 | 57.954 | 2922.628 | 2726.287 | 292.680 | 192.826 | 0.105 | 0.000 | 32.068 | 0 | 0 |
| A X | prose2 | 1 | 57.765 | 2934.956 | 2735.236 | 297.260 | 195.266 | 0.068 | 0.000 | 32.143 | 0 | 0 |
| A X | coding2 | 1 | 63.660 | 2710.893 | 2481.932 | 341.339 | 224.910 | 0.129 | 0.000 | 28.566 | 0 | 0 |
| A X | coding2 | 2 | 63.398 | 2721.517 | 2492.197 | 345.322 | 232.190 | 0.060 | 0.000 | 28.604 | 0 | 0 |
| A X | prose2 | 2 | 56.263 | 3007.290 | 2808.264 | 295.748 | 193.597 | 0.077 | 0.000 | 33.093 | 0 | 0 |
| A X | prose2 | 2 | 56.682 | 2986.710 | 2787.463 | 296.439 | 194.547 | 0.061 | 0.000 | 32.827 | 0 | 0 |
| A X | coding2 | 2 | 63.810 | 2701.933 | 2476.104 | 337.996 | 224.410 | 0.062 | 0.000 | 28.500 | 0 | 0 |
| A X | prose2 | 1 | 58.743 | 2933.504 | 2689.685 | 340.057 | 192.552 | 0.075 | 0.000 | 31.605 | 0 | 0 |
| A X | coding2 | 1 | 62.929 | 2736.179 | 2510.749 | 337.360 | 224.018 | 0.094 | 0.000 | 28.936 | 0 | 0 |
| A X | prose2 | 0 | 58.205 | 2913.150 | 2714.524 | 295.040 | 192.969 | 0.084 | 0.000 | 31.911 | 0 | 0 |
| A X | coding2 | 0 | 64.173 | 2688.060 | 2462.105 | 335.511 | 219.338 | 0.106 | 0.000 | 28.384 | 0 | 0 |
| A X | prose1 | 2 | 39.150 | 2216.015 | 2017.879 | 198.136 | 0.000 | 0.000 | 0.000 | 25.549 | 0 | 0 |
| A X | coding1 | 2 | 39.520 | 2226.667 | 1998.998 | 227.668 | 0.000 | 0.000 | 0.000 | 25.304 | 0 | 0 |
| A X | prose1 | 1 | 39.119 | 2224.591 | 2019.494 | 205.097 | 0.000 | 0.000 | 0.000 | 25.562 | 0 | 0 |
| A X | coding1 | 1 | 39.376 | 2232.512 | 2006.276 | 226.236 | 0.000 | 0.000 | 0.000 | 25.405 | 0 | 0 |
| A X | prose1 | 0 | 39.421 | 2201.700 | 2004.024 | 197.676 | 0.000 | 0.000 | 0.000 | 25.369 | 0 | 0 |
| A X | coding1 | 0 | 39.317 | 2235.593 | 2009.321 | 226.272 | 0.000 | 0.000 | 0.000 | 25.438 | 0 | 0 |
| A hold | prose2 | 0 | 59.377 | 2816.131 | 2660.965 | 226.131 | 142.105 | 437.987 | 5.465 | 45.683 | 69 | 127 |
| A hold | prose2 | 1 | 63.735 | 2638.092 | 2479.021 | 231.302 | 144.625 | 416.182 | 5.505 | 49.750 | 82 | 138 |
| A hold | prose2 | 2 | 59.758 | 2779.517 | 2643.983 | 202.852 | 134.723 | 202.853 | 5.656 | 47.882 | 68 | 139 |
| A hold | prose2 | 2 | 61.298 | 2714.604 | 2577.562 | 199.858 | 125.782 | 158.823 | 5.615 | 47.746 | 69 | 140 |
| A hold | prose2 | 1 | 64.672 | 2588.836 | 2443.112 | 221.220 | 151.128 | 411.406 | 5.518 | 48.730 | 82 | 136 |
| A hold | prose2 | 0 | 61.997 | 2700.922 | 2548.493 | 221.684 | 138.759 | 423.551 | 5.474 | 43.410 | 69 | 125 |
| B | coding1 | 0 | 84.833 | 1166.945 | 931.245 | 235.700 | 0.000 | 0.000 | 4.825 | 57.630 | 64 | 71 |
| B | prose1 | 0 | 40.584 | 2171.106 | 1946.559 | 224.547 | 0.000 | 0.000 | 4.520 | 41.941 | 38 | 70 |
| B | prose1 | 1 | 41.076 | 2126.755 | 1923.253 | 203.502 | 0.000 | 0.000 | 4.566 | 43.629 | 39 | 80 |
| B | coding1 | 1 | 84.459 | 1171.407 | 935.362 | 236.045 | 0.000 | 0.000 | 4.672 | 58.048 | 64 | 71 |
| B | coding1 | 2 | 89.364 | 1141.796 | 884.023 | 257.773 | 0.000 | 0.000 | 4.656 | 54.608 | 64 | 71 |
| B | prose1 | 2 | 48.388 | 1852.945 | 1632.636 | 220.310 | 0.000 | 0.000 | 5.201 | 45.966 | 47 | 73 |
| B | coding2 | 0 | 124.524 | 1515.125 | 1268.827 | 358.070 | 223.680 | 0.133 | 5.441 | 60.139 | 126 | 136 |
| B | prose2 | 0 | 66.215 | 2593.558 | 2386.182 | 305.850 | 197.084 | 0.071 | 5.506 | 49.332 | 80 | 151 |
| B | prose2 | 1 | 61.044 | 2792.265 | 2588.312 | 312.695 | 217.701 | 257.485 | 5.649 | 50.429 | 78 | 149 |
| B | coding2 | 1 | 124.260 | 1505.701 | 1271.524 | 356.005 | 243.892 | 0.084 | 5.396 | 59.122 | 126 | 136 |
| B | coding2 | 2 | 124.283 | 1514.631 | 1271.295 | 363.069 | 239.684 | 0.338 | 5.414 | 59.378 | 126 | 136 |
| B | prose2 | 2 | 58.806 | 2904.184 | 2686.810 | 317.168 | 199.695 | 45.554 | 5.655 | 56.795 | 80 | 154 |
| B | prose2 | 2 | 59.874 | 2864.160 | 2638.864 | 329.703 | 209.025 | 136.914 | 6.060 | 52.482 | 78 | 155 |
| B | coding2 | 2 | 121.820 | 1529.113 | 1296.994 | 359.005 | 253.984 | 0.152 | 5.417 | 60.040 | 126 | 136 |
| B | prose2 | 1 | 53.144 | 3189.236 | 2973.028 | 314.819 | 197.287 | 297.409 | 5.905 | 60.629 | 79 | 150 |
| B | coding2 | 1 | 123.492 | 1521.982 | 1279.439 | 364.819 | 244.768 | 0.147 | 5.402 | 59.580 | 126 | 136 |
| B | prose2 | 0 | 62.605 | 2726.077 | 2523.780 | 307.008 | 209.631 | 0.109 | 5.523 | 52.440 | 80 | 153 |
| B | coding2 | 0 | 125.238 | 1492.022 | 1261.598 | 342.898 | 225.170 | 0.096 | 5.408 | 59.667 | 126 | 136 |
| B | prose1 | 2 | 51.150 | 1746.211 | 1544.477 | 201.734 | 0.000 | 0.000 | 4.545 | 38.482 | 44 | 68 |
| B | coding1 | 2 | 95.991 | 1072.927 | 822.991 | 249.936 | 0.000 | 0.000 | 4.673 | 50.518 | 64 | 69 |
| B | prose1 | 1 | 44.829 | 1963.993 | 1762.268 | 201.725 | 0.000 | 0.000 | 4.624 | 39.550 | 39 | 78 |
| B | coding1 | 1 | 93.589 | 1073.271 | 844.113 | 229.157 | 0.000 | 0.000 | 6.062 | 50.569 | 64 | 70 |
| B | prose1 | 0 | 44.919 | 1980.880 | 1758.703 | 222.177 | 0.000 | 0.000 | 4.515 | 37.472 | 38 | 72 |
| B | coding1 | 0 | 97.968 | 1049.811 | 806.388 | 243.423 | 0.000 | 0.000 | 4.665 | 49.420 | 64 | 70 |
| B X | coding1 | 0 | 39.631 | 2220.549 | 1993.369 | 227.180 | 0.000 | 0.000 | 0.000 | 25.227 | 0 | 0 |
| B X | prose1 | 0 | 39.655 | 2189.231 | 1992.203 | 197.028 | 0.000 | 0.000 | 0.000 | 25.221 | 0 | 0 |
| B X | prose1 | 1 | 39.674 | 2188.411 | 1991.245 | 197.166 | 0.000 | 0.000 | 0.000 | 25.211 | 0 | 0 |
| B X | coding1 | 1 | 39.657 | 2216.576 | 1992.083 | 224.494 | 0.000 | 0.000 | 0.000 | 25.209 | 0 | 0 |
| B X | coding1 | 2 | 39.759 | 2216.278 | 1986.993 | 229.285 | 0.000 | 0.000 | 0.000 | 25.148 | 0 | 0 |
| B X | prose1 | 2 | 33.968 | 2522.987 | 2325.724 | 197.263 | 0.000 | 0.000 | 0.000 | 29.451 | 0 | 0 |
| B X | coding2 | 0 | 64.375 | 2678.027 | 2454.352 | 333.881 | 220.567 | 0.091 | 0.000 | 28.270 | 0 | 0 |
| B X | prose2 | 0 | 57.978 | 2921.786 | 2725.181 | 292.855 | 192.604 | 0.129 | 0.000 | 32.060 | 0 | 0 |
| B X | prose2 | 1 | 58.670 | 2890.084 | 2693.046 | 293.096 | 192.279 | 0.057 | 0.000 | 31.645 | 0 | 0 |
| B X | coding2 | 1 | 64.250 | 2688.383 | 2459.139 | 338.717 | 219.111 | 0.095 | 0.000 | 28.337 | 0 | 0 |
| B X | coding2 | 2 | 61.338 | 2799.605 | 2575.888 | 333.564 | 219.902 | 0.066 | 0.000 | 29.817 | 0 | 0 |
| B X | prose2 | 2 | 55.790 | 3028.001 | 2832.046 | 293.090 | 194.436 | 0.084 | 0.000 | 33.379 | 0 | 0 |
| B X | prose2 | 2 | 57.393 | 2949.985 | 2752.936 | 293.109 | 192.206 | 0.110 | 0.000 | 32.411 | 0 | 0 |
| B X | coding2 | 2 | 64.449 | 2676.138 | 2451.550 | 334.752 | 220.481 | 0.103 | 0.000 | 28.242 | 0 | 0 |
| B X | prose2 | 1 | 58.850 | 2880.239 | 2684.771 | 291.535 | 192.275 | 0.081 | 0.000 | 31.544 | 0 | 0 |
| B X | coding2 | 1 | 60.595 | 2831.088 | 2607.479 | 333.302 | 219.517 | 0.089 | 0.000 | 30.216 | 0 | 0 |
| B X | prose2 | 0 | 58.635 | 2893.801 | 2694.641 | 295.548 | 192.912 | 0.090 | 0.000 | 31.657 | 0 | 0 |
| B X | coding2 | 0 | 64.359 | 2680.141 | 2454.981 | 335.187 | 220.130 | 0.082 | 0.000 | 28.284 | 0 | 0 |
| B X | prose1 | 2 | 39.718 | 2185.369 | 1989.016 | 196.354 | 0.000 | 0.000 | 0.000 | 25.180 | 0 | 0 |
| B X | coding1 | 2 | 39.612 | 2217.626 | 1994.354 | 223.272 | 0.000 | 0.000 | 0.000 | 25.244 | 0 | 0 |
| B X | prose1 | 1 | 39.667 | 2187.817 | 1991.591 | 196.226 | 0.000 | 0.000 | 0.000 | 25.207 | 0 | 0 |
| B X | coding1 | 1 | 39.623 | 2217.607 | 1993.793 | 223.813 | 0.000 | 0.000 | 0.000 | 25.231 | 0 | 0 |
| B X | prose1 | 0 | 37.093 | 2327.384 | 2129.805 | 197.579 | 0.000 | 0.000 | 0.000 | 26.963 | 0 | 0 |
| B X | coding1 | 0 | 39.676 | 2215.032 | 1991.140 | 223.892 | 0.000 | 0.000 | 0.000 | 25.206 | 0 | 0 |
| B hold | prose2 | 0 | 57.009 | 2917.478 | 2771.479 | 221.954 | 152.116 | 558.589 | 5.387 | 46.658 | 69 | 145 |
| B hold | prose2 | 1 | 63.246 | 2657.980 | 2498.175 | 233.894 | 148.316 | 543.355 | 5.446 | 50.796 | 85 | 144 |
| B hold | prose2 | 2 | 60.075 | 2768.909 | 2630.037 | 203.505 | 129.470 | 210.354 | 5.558 | 47.711 | 68 | 141 |
| B hold | prose2 | 2 | 61.139 | 2716.997 | 2584.276 | 198.986 | 132.744 | 198.625 | 5.502 | 46.831 | 68 | 140 |
| B hold | prose2 | 1 | 65.252 | 2568.010 | 2421.363 | 221.533 | 149.932 | 534.677 | 5.402 | 48.808 | 85 | 143 |
| B hold | prose2 | 0 | 54.776 | 3028.846 | 2884.478 | 217.648 | 146.750 | 491.313 | 10.640 | 46.037 | 71 | 150 |
| C | coding1 | 0 | 96.251 | 1051.002 | 820.772 | 230.230 | 0.000 | 0.000 | 4.702 | 50.279 | 64 | 71 |
| C | prose1 | 0 | 48.861 | 1821.756 | 1616.835 | 204.922 | 0.000 | 0.000 | 4.505 | 36.016 | 40 | 72 |
| C | prose1 | 1 | 48.364 | 1835.230 | 1633.445 | 201.785 | 0.000 | 0.000 | 4.573 | 36.366 | 39 | 73 |
| C | coding1 | 1 | 98.471 | 1033.013 | 802.269 | 230.744 | 0.000 | 0.000 | 4.652 | 49.163 | 64 | 68 |
| C | coding1 | 2 | 99.130 | 1026.509 | 796.936 | 229.573 | 0.000 | 0.000 | 4.674 | 48.802 | 64 | 68 |
| C | prose1 | 2 | 53.959 | 1665.893 | 1464.087 | 201.806 | 0.000 | 0.000 | 4.527 | 36.276 | 43 | 65 |
| C | coding2 | 0 | 116.203 | 1819.106 | 1359.686 | 571.286 | 223.853 | 36.767 | 5.592 | 58.415 | 124 | 134 |
| C | prose2 | 0 | 66.554 | 2575.913 | 2373.995 | 301.706 | 199.713 | 40.295 | 5.514 | 51.987 | 85 | 193 |
| C | prose2 | 1 | 62.624 | 2725.628 | 2522.983 | 301.057 | 196.962 | 265.245 | 5.544 | 53.793 | 84 | 195 |
| C | coding2 | 1 | 119.646 | 1549.089 | 1320.560 | 340.398 | 223.878 | 32.619 | 5.490 | 56.399 | 124 | 133 |
| C | coding2 | 2 | 118.271 | 1564.639 | 1335.915 | 341.062 | 224.821 | 32.791 | 5.517 | 57.182 | 124 | 138 |
| C | prose2 | 2 | 65.881 | 2603.189 | 2398.277 | 303.043 | 196.337 | 0.096 | 5.563 | 54.049 | 85 | 196 |
| C | prose2 | 2 | 66.473 | 2578.286 | 2376.922 | 299.934 | 197.282 | 0.089 | 5.672 | 53.351 | 85 | 196 |
| C | coding2 | 2 | 117.977 | 1568.390 | 1339.247 | 341.377 | 224.596 | 33.351 | 5.488 | 57.426 | 124 | 138 |
| C | prose2 | 1 | 63.514 | 2688.211 | 2487.637 | 299.568 | 198.125 | 257.453 | 5.530 | 52.931 | 84 | 193 |
| C | coding2 | 1 | 112.092 | 1639.248 | 1409.552 | 341.744 | 224.167 | 0.093 | 5.398 | 68.985 | 126 | 138 |
| C | prose2 | 0 | 67.754 | 2533.552 | 2331.953 | 300.241 | 197.425 | 33.120 | 5.495 | 51.043 | 85 | 193 |
| C | coding2 | 0 | 118.995 | 1556.523 | 1327.788 | 340.585 | 223.821 | 33.232 | 5.728 | 56.583 | 124 | 134 |
| C | prose1 | 2 | 54.302 | 1656.418 | 1454.835 | 201.584 | 0.000 | 0.000 | 4.532 | 36.008 | 43 | 65 |
| C | coding1 | 2 | 96.965 | 1043.603 | 814.730 | 228.873 | 0.000 | 0.000 | 4.667 | 49.977 | 64 | 71 |
| C | prose1 | 1 | 48.975 | 1813.615 | 1613.063 | 200.552 | 0.000 | 0.000 | 4.655 | 35.783 | 39 | 73 |
| C | coding1 | 1 | 71.999 | 1325.887 | 1097.235 | 228.653 | 0.000 | 0.000 | 4.656 | 68.860 | 64 | 71 |
| C | prose1 | 0 | 48.983 | 1816.595 | 1612.807 | 203.788 | 0.000 | 0.000 | 4.510 | 35.923 | 40 | 73 |
| C | coding1 | 0 | 98.450 | 1032.364 | 802.441 | 229.924 | 0.000 | 0.000 | 4.725 | 49.217 | 64 | 70 |
| C X | coding1 | 0 | 39.668 | 2214.500 | 1991.542 | 222.958 | 0.000 | 0.000 | 0.000 | 25.204 | 0 | 0 |
| C X | prose1 | 0 | 39.610 | 2191.678 | 1994.464 | 197.214 | 0.000 | 0.000 | 0.000 | 25.249 | 0 | 0 |
| C X | prose1 | 1 | 39.704 | 2186.327 | 1989.735 | 196.592 | 0.000 | 0.000 | 0.000 | 25.192 | 0 | 0 |
| C X | coding1 | 1 | 39.652 | 2215.707 | 1992.345 | 223.362 | 0.000 | 0.000 | 0.000 | 25.217 | 0 | 0 |
| C X | coding1 | 2 | 34.333 | 2525.624 | 2301.025 | 224.599 | 0.000 | 0.000 | 0.000 | 29.136 | 0 | 0 |
| C X | prose1 | 2 | 39.768 | 2187.076 | 1986.533 | 200.543 | 0.000 | 0.000 | 0.000 | 25.142 | 0 | 0 |
| C X | coding2 | 0 | 64.385 | 2678.186 | 2453.995 | 334.081 | 219.925 | 0.114 | 0.000 | 28.275 | 0 | 0 |
| C X | prose2 | 0 | 58.543 | 2897.542 | 2698.868 | 295.259 | 193.307 | 0.109 | 0.000 | 31.715 | 0 | 0 |
| C X | prose2 | 1 | 58.973 | 2876.289 | 2679.199 | 292.953 | 191.855 | 0.092 | 0.000 | 31.482 | 0 | 0 |
| C X | coding2 | 1 | 64.369 | 2679.285 | 2454.603 | 334.372 | 219.492 | 0.110 | 0.000 | 28.293 | 0 | 0 |
| C X | coding2 | 2 | 64.323 | 2680.793 | 2456.349 | 334.599 | 220.477 | 0.153 | 0.000 | 28.290 | 0 | 0 |
| C X | prose2 | 2 | 54.569 | 3092.356 | 2895.410 | 292.817 | 191.960 | 0.204 | 0.000 | 34.215 | 0 | 0 |
| C X | prose2 | 2 | 57.218 | 2958.726 | 2761.362 | 292.952 | 191.426 | 0.082 | 0.000 | 32.520 | 0 | 0 |
| C X | coding2 | 2 | 64.387 | 2678.512 | 2453.896 | 334.313 | 219.545 | 0.108 | 0.000 | 28.278 | 0 | 0 |
| C X | prose2 | 1 | 59.063 | 2874.053 | 2675.110 | 294.922 | 192.133 | 0.093 | 0.000 | 31.423 | 0 | 0 |
| C X | coding2 | 1 | 60.198 | 2848.480 | 2624.662 | 416.806 | 386.135 | 0.130 | 0.000 | 28.323 | 0 | 0 |
| C X | prose2 | 0 | 58.594 | 2894.197 | 2696.542 | 293.648 | 192.124 | 0.083 | 0.000 | 31.699 | 0 | 0 |
| C X | coding2 | 0 | 64.411 | 2677.455 | 2452.998 | 333.548 | 218.259 | 0.090 | 0.000 | 28.278 | 0 | 0 |
| C X | prose1 | 2 | 39.755 | 2185.923 | 1987.167 | 198.755 | 0.000 | 0.000 | 0.000 | 25.150 | 0 | 0 |
| C X | coding1 | 2 | 39.622 | 2218.596 | 1993.850 | 224.746 | 0.000 | 0.000 | 0.000 | 25.240 | 0 | 0 |
| C X | prose1 | 1 | 39.676 | 2187.514 | 1991.138 | 196.376 | 0.000 | 0.000 | 0.000 | 25.204 | 0 | 0 |
| C X | coding1 | 1 | 39.637 | 2217.555 | 1993.108 | 224.447 | 0.000 | 0.000 | 0.000 | 25.235 | 0 | 0 |
| C X | prose1 | 0 | 39.690 | 2187.471 | 1990.449 | 197.022 | 0.000 | 0.000 | 0.000 | 25.192 | 0 | 0 |
| C X | coding1 | 0 | 39.613 | 2358.453 | 1994.293 | 364.159 | 0.000 | 0.000 | 0.000 | 25.242 | 0 | 0 |
| C hold | prose2 | 0 | 61.245 | 2725.496 | 2579.801 | 222.647 | 154.148 | 463.772 | 5.479 | 46.192 | 74 | 138 |
| C hold | prose2 | 1 | 62.697 | 2677.651 | 2520.060 | 229.140 | 143.318 | 326.134 | 5.484 | 55.225 | 86 | 174 |
| C hold | prose2 | 2 | 58.479 | 2839.409 | 2701.841 | 201.535 | 128.138 | 157.301 | 5.578 | 51.812 | 71 | 176 |
| C hold | prose2 | 2 | 59.336 | 2794.689 | 2662.804 | 200.836 | 138.118 | 157.416 | 5.549 | 50.744 | 71 | 173 |
| C hold | prose2 | 1 | 63.271 | 2645.248 | 2497.190 | 223.656 | 151.344 | 325.772 | 5.487 | 54.390 | 86 | 174 |
| C hold | prose2 | 0 | 58.734 | 2833.148 | 2690.089 | 216.617 | 147.253 | 613.142 | 5.406 | 47.262 | 74 | 137 |
| D | coding1 | 0 | 97.002 | 1043.387 | 814.415 | 228.972 | 0.000 | 0.000 | 4.779 | 49.830 | 64 | 68 |
| D | prose1 | 0 | 48.297 | 1839.105 | 1635.717 | 203.389 | 0.000 | 0.000 | 4.530 | 37.521 | 41 | 84 |
| D | prose1 | 1 | 52.716 | 1700.867 | 1498.607 | 202.260 | 0.000 | 0.000 | 4.554 | 37.230 | 43 | 76 |
| D | coding1 | 1 | 90.750 | 1099.173 | 870.526 | 228.647 | 0.000 | 0.000 | 4.675 | 50.044 | 63 | 74 |
| D | coding1 | 2 | 98.635 | 1031.290 | 800.931 | 230.358 | 0.000 | 0.000 | 4.696 | 49.011 | 64 | 68 |
| D | prose1 | 2 | 57.308 | 1580.865 | 1378.522 | 202.343 | 0.000 | 0.000 | 4.713 | 37.216 | 46 | 71 |
| D | coding2 | 0 | 108.708 | 1704.729 | 1453.441 | 363.200 | 224.012 | 0.080 | 5.487 | 76.784 | 128 | 136 |
| D | prose2 | 0 | 68.436 | 2509.989 | 2308.720 | 301.033 | 199.666 | 78.228 | 5.431 | 43.868 | 76 | 134 |
| D | prose2 | 1 | 64.681 | 2644.537 | 2442.752 | 300.035 | 196.702 | 118.623 | 5.503 | 45.996 | 74 | 134 |
| D | coding2 | 1 | 128.496 | 1460.316 | 1229.615 | 342.431 | 223.661 | 0.164 | 5.373 | 57.742 | 126 | 136 |
| D | coding2 | 2 | 129.292 | 1451.812 | 1222.044 | 341.761 | 224.242 | 0.063 | 5.368 | 57.274 | 126 | 136 |
| D | prose2 | 2 | 68.165 | 2519.479 | 2317.890 | 301.319 | 199.681 | 37.475 | 5.507 | 45.121 | 76 | 123 |
| D | prose2 | 2 | 68.810 | 2497.216 | 2296.181 | 299.130 | 196.432 | 31.422 | 5.481 | 44.794 | 76 | 123 |
| D | coding2 | 2 | 129.061 | 1456.231 | 1224.230 | 344.261 | 224.642 | 0.083 | 5.365 | 57.362 | 126 | 136 |
| D | prose2 | 1 | 65.376 | 2619.130 | 2416.779 | 300.569 | 196.652 | 118.760 | 5.484 | 45.400 | 74 | 133 |
| D | coding2 | 1 | 112.689 | 1631.607 | 1402.094 | 342.308 | 225.759 | 0.101 | 5.496 | 68.349 | 126 | 138 |
| D | prose2 | 0 | 69.098 | 2488.456 | 2286.610 | 300.833 | 198.177 | 74.750 | 5.391 | 43.493 | 76 | 133 |
| D | coding2 | 0 | 111.452 | 1646.835 | 1417.656 | 341.517 | 224.802 | 37.846 | 5.778 | 65.497 | 125 | 137 |
| D | prose1 | 2 | 57.077 | 1585.845 | 1384.098 | 201.748 | 0.000 | 0.000 | 4.541 | 37.541 | 46 | 71 |
| D | coding1 | 2 | 98.672 | 1033.597 | 800.634 | 232.963 | 0.000 | 0.000 | 4.693 | 49.036 | 64 | 68 |
| D | prose1 | 1 | 52.602 | 1703.139 | 1501.855 | 201.284 | 0.000 | 0.000 | 4.536 | 37.326 | 43 | 76 |
| D | coding1 | 1 | 91.816 | 1090.433 | 860.420 | 230.013 | 0.000 | 0.000 | 4.670 | 49.420 | 63 | 74 |
| D | prose1 | 0 | 44.181 | 1990.130 | 1788.101 | 202.028 | 0.000 | 0.000 | 4.512 | 42.653 | 42 | 86 |
| D | coding1 | 0 | 97.843 | 1036.596 | 807.412 | 229.184 | 0.000 | 0.000 | 4.687 | 49.456 | 64 | 68 |
| D X | coding1 | 0 | 39.768 | 2211.116 | 1986.524 | 224.593 | 0.000 | 0.000 | 0.000 | 25.143 | 0 | 0 |
| D X | prose1 | 0 | 39.766 | 2188.887 | 1986.632 | 202.256 | 0.000 | 0.000 | 0.000 | 25.144 | 0 | 0 |
| D X | prose1 | 1 | 39.577 | 2192.636 | 1996.112 | 196.524 | 0.000 | 0.000 | 0.000 | 25.266 | 0 | 0 |
| D X | coding1 | 1 | 39.615 | 2218.801 | 1994.183 | 224.618 | 0.000 | 0.000 | 0.000 | 25.242 | 0 | 0 |
| D X | coding1 | 2 | 36.178 | 2408.366 | 2183.667 | 224.699 | 0.000 | 0.000 | 0.000 | 27.651 | 0 | 0 |
| D X | prose1 | 2 | 39.653 | 2189.535 | 1992.269 | 197.267 | 0.000 | 0.000 | 0.000 | 25.221 | 0 | 0 |
| D X | coding2 | 0 | 64.251 | 2683.229 | 2459.108 | 334.281 | 220.526 | 0.092 | 0.000 | 28.331 | 0 | 0 |
| D X | prose2 | 0 | 58.569 | 2895.168 | 2697.691 | 294.213 | 193.660 | 0.178 | 0.000 | 31.698 | 0 | 0 |
| D X | prose2 | 1 | 58.790 | 2884.922 | 2687.511 | 292.756 | 190.900 | 0.111 | 0.000 | 31.595 | 0 | 0 |
| D X | coding2 | 1 | 64.220 | 2685.294 | 2460.281 | 334.716 | 219.615 | 0.092 | 0.000 | 28.361 | 0 | 0 |
| D X | coding2 | 2 | 64.348 | 2680.095 | 2455.398 | 335.220 | 221.183 | 0.236 | 0.000 | 28.279 | 0 | 0 |
| D X | prose2 | 2 | 55.605 | 3037.629 | 2841.460 | 292.238 | 192.284 | 0.103 | 0.000 | 33.519 | 0 | 0 |
| D X | prose2 | 2 | 57.351 | 2951.781 | 2754.942 | 292.841 | 192.152 | 0.080 | 0.000 | 32.438 | 0 | 0 |
| D X | coding2 | 2 | 64.303 | 2681.461 | 2457.132 | 334.346 | 220.253 | 0.099 | 0.000 | 28.301 | 0 | 0 |
| D X | prose2 | 1 | 58.941 | 2877.799 | 2680.665 | 294.605 | 195.107 | 0.083 | 0.000 | 31.458 | 0 | 0 |
| D X | coding2 | 1 | 60.990 | 2815.466 | 2590.574 | 334.474 | 219.383 | 0.175 | 0.000 | 30.007 | 0 | 0 |
| D X | prose2 | 0 | 58.513 | 2897.004 | 2700.265 | 293.110 | 193.005 | 0.094 | 0.000 | 31.730 | 0 | 0 |
| D X | coding2 | 0 | 64.353 | 2679.268 | 2455.193 | 333.998 | 220.053 | 0.166 | 0.000 | 28.277 | 0 | 0 |
| D X | prose1 | 2 | 39.561 | 2193.771 | 1996.913 | 196.858 | 0.000 | 0.000 | 0.000 | 25.279 | 0 | 0 |
| D X | coding1 | 2 | 39.646 | 2217.745 | 1992.613 | 225.132 | 0.000 | 0.000 | 0.000 | 25.223 | 0 | 0 |
| D X | prose1 | 1 | 39.653 | 2189.238 | 1992.269 | 196.969 | 0.000 | 0.000 | 0.000 | 25.219 | 0 | 0 |
| D X | coding1 | 1 | 39.696 | 2218.646 | 1990.117 | 228.529 | 0.000 | 0.000 | 0.000 | 25.195 | 0 | 0 |
| D X | prose1 | 0 | 39.665 | 2189.161 | 1991.658 | 197.503 | 0.000 | 0.000 | 0.000 | 25.208 | 0 | 0 |
| D X | coding1 | 0 | 38.200 | 2292.956 | 2068.085 | 224.871 | 0.000 | 0.000 | 0.000 | 26.182 | 0 | 0 |
| D hold | prose2 | 0 | 57.897 | 2873.322 | 2728.981 | 218.417 | 148.395 | 475.278 | 5.395 | 43.962 | 64 | 115 |
| D hold | prose2 | 1 | 65.224 | 2575.170 | 2422.405 | 228.853 | 152.374 | 380.802 | 5.423 | 46.617 | 79 | 121 |
| D hold | prose2 | 2 | 62.453 | 2667.711 | 2529.897 | 202.213 | 129.018 | 120.507 | 5.503 | 45.429 | 66 | 118 |
| D hold | prose2 | 2 | 62.758 | 2649.203 | 2517.606 | 197.658 | 132.247 | 121.041 | 5.504 | 45.076 | 66 | 118 |
| D hold | prose2 | 1 | 65.912 | 2554.028 | 2397.151 | 227.214 | 140.901 | 375.486 | 5.429 | 46.320 | 79 | 121 |
| D hold | prose2 | 0 | 59.890 | 2786.443 | 2638.192 | 221.466 | 146.647 | 457.045 | 5.381 | 42.306 | 64 | 113 |
| A2 | coding1 | 0 | 96.618 | 1046.483 | 817.654 | 228.829 | 0.000 | 0.000 | 4.741 | 50.124 | 64 | 69 |
| A2 | prose1 | 0 | 49.235 | 1806.834 | 1604.561 | 202.273 | 0.000 | 0.000 | 4.509 | 35.695 | 40 | 71 |
| A2 | prose1 | 1 | 48.712 | 1946.385 | 1621.774 | 324.611 | 0.000 | 0.000 | 4.603 | 36.095 | 39 | 73 |
| A2 | coding1 | 1 | 97.920 | 1035.216 | 806.781 | 228.435 | 0.000 | 0.000 | 4.647 | 49.464 | 64 | 70 |
| A2 | coding1 | 2 | 97.845 | 1036.534 | 807.400 | 229.134 | 0.000 | 0.000 | 4.634 | 49.535 | 64 | 70 |
| A2 | prose1 | 2 | 54.430 | 1652.185 | 1451.399 | 200.786 | 0.000 | 0.000 | 4.519 | 35.919 | 43 | 65 |
| A2 | coding2 | 0 | 118.759 | 1793.713 | 1330.421 | 575.780 | 225.068 | 0.105 | 11.854 | 57.536 | 126 | 136 |
| A2 | prose2 | 0 | 70.062 | 2456.877 | 2255.135 | 299.733 | 196.122 | 77.414 | 5.416 | 46.432 | 82 | 152 |
| A2 | prose2 | 1 | 65.926 | 2598.018 | 2396.634 | 299.590 | 196.633 | 115.210 | 5.628 | 48.649 | 81 | 152 |
| A2 | coding2 | 1 | 128.386 | 1460.161 | 1230.662 | 341.043 | 223.265 | 0.084 | 5.425 | 57.844 | 126 | 136 |
| A2 | coding2 | 2 | 128.597 | 1457.598 | 1228.642 | 340.596 | 223.493 | 0.098 | 5.377 | 57.679 | 126 | 136 |
| A2 | prose2 | 2 | 67.394 | 2546.616 | 2344.436 | 301.577 | 199.009 | 0.088 | 5.515 | 48.214 | 79 | 152 |
| A2 | prose2 | 2 | 68.109 | 2520.652 | 2319.823 | 298.907 | 196.326 | 0.340 | 5.527 | 47.667 | 79 | 152 |
| A2 | coding2 | 2 | 128.557 | 1459.158 | 1229.024 | 342.466 | 224.817 | 0.100 | 5.555 | 57.485 | 126 | 136 |
| A2 | prose2 | 1 | 66.628 | 2571.712 | 2371.372 | 299.113 | 197.684 | 114.288 | 5.511 | 48.135 | 81 | 152 |
| A2 | coding2 | 1 | 128.117 | 1465.868 | 1233.243 | 345.104 | 225.123 | 0.257 | 5.357 | 57.881 | 126 | 136 |
| A2 | prose2 | 0 | 70.880 | 2430.333 | 2229.124 | 299.397 | 196.594 | 74.404 | 5.417 | 45.783 | 82 | 152 |
| A2 | coding2 | 0 | 128.741 | 1457.801 | 1227.268 | 342.438 | 223.976 | 0.066 | 5.367 | 57.645 | 126 | 136 |
| A2 | prose1 | 2 | 54.381 | 1653.660 | 1452.716 | 200.944 | 0.000 | 0.000 | 4.519 | 35.959 | 43 | 65 |
| A2 | coding1 | 2 | 98.479 | 1030.943 | 802.202 | 228.741 | 0.000 | 0.000 | 4.638 | 49.207 | 64 | 70 |
| A2 | prose1 | 1 | 48.835 | 1819.198 | 1617.698 | 201.500 | 0.000 | 0.000 | 4.610 | 35.961 | 39 | 73 |
| A2 | coding1 | 1 | 97.763 | 1036.963 | 808.079 | 228.885 | 0.000 | 0.000 | 4.668 | 49.570 | 64 | 70 |
| A2 | prose1 | 0 | 39.306 | 2211.366 | 2009.855 | 201.511 | 0.000 | 0.000 | 4.512 | 45.852 | 40 | 78 |
| A2 | coding1 | 0 | 98.261 | 1035.659 | 803.980 | 231.679 | 0.000 | 0.000 | 4.682 | 49.258 | 64 | 70 |
| A2 X | coding1 | 0 | 39.629 | 2217.347 | 1993.467 | 223.880 | 0.000 | 0.000 | 0.000 | 25.237 | 0 | 0 |
| A2 X | prose1 | 0 | 39.702 | 2186.471 | 1989.849 | 196.623 | 0.000 | 0.000 | 0.000 | 25.192 | 0 | 0 |
| A2 X | prose1 | 1 | 39.659 | 2187.951 | 1992.005 | 195.947 | 0.000 | 0.000 | 0.000 | 25.209 | 0 | 0 |
| A2 X | coding1 | 1 | 39.683 | 2215.743 | 1990.794 | 224.949 | 0.000 | 0.000 | 0.000 | 25.200 | 0 | 0 |
| A2 X | coding1 | 2 | 33.750 | 2563.863 | 2340.750 | 223.114 | 0.000 | 0.000 | 0.000 | 29.621 | 0 | 0 |
| A2 X | prose1 | 2 | 39.717 | 2187.024 | 1989.056 | 197.967 | 0.000 | 0.000 | 0.000 | 25.183 | 0 | 0 |
| A2 X | coding2 | 0 | 64.367 | 2680.162 | 2454.666 | 336.058 | 221.200 | 0.311 | 0.000 | 28.276 | 0 | 0 |
| A2 X | prose2 | 0 | 58.580 | 2893.613 | 2697.145 | 292.698 | 192.591 | 0.109 | 0.000 | 31.697 | 0 | 0 |
| A2 X | prose2 | 1 | 59.012 | 2874.527 | 2677.404 | 293.761 | 193.413 | 0.076 | 0.000 | 31.432 | 0 | 0 |
| A2 X | coding2 | 1 | 64.316 | 2680.398 | 2456.612 | 333.780 | 220.130 | 0.146 | 0.000 | 28.312 | 0 | 0 |
| A2 X | coding2 | 2 | 64.473 | 2675.111 | 2450.644 | 334.385 | 219.961 | 0.071 | 0.000 | 28.235 | 0 | 0 |
| A2 X | prose2 | 2 | 57.308 | 2953.388 | 2757.054 | 292.709 | 192.880 | 0.083 | 0.000 | 32.453 | 0 | 0 |
| A2 X | prose2 | 2 | 57.377 | 2950.070 | 2753.706 | 292.515 | 192.430 | 0.091 | 0.000 | 32.423 | 0 | 0 |
| A2 X | coding2 | 2 | 64.159 | 2685.376 | 2462.625 | 333.307 | 221.189 | 0.296 | 0.000 | 28.360 | 0 | 0 |
| A2 X | prose2 | 1 | 59.051 | 2871.434 | 2675.651 | 292.005 | 192.584 | 0.310 | 0.000 | 31.425 | 0 | 0 |
| A2 X | coding2 | 1 | 58.925 | 2905.726 | 2681.392 | 334.562 | 220.654 | 0.120 | 0.000 | 31.145 | 0 | 0 |
| A2 X | prose2 | 0 | 58.480 | 2898.225 | 2701.764 | 294.435 | 196.077 | 0.247 | 0.000 | 31.707 | 0 | 0 |
| A2 X | coding2 | 0 | 64.381 | 2676.920 | 2454.136 | 332.558 | 219.685 | 0.144 | 0.000 | 28.276 | 0 | 0 |
| A2 X | prose1 | 2 | 39.687 | 2186.628 | 1990.568 | 196.060 | 0.000 | 0.000 | 0.000 | 25.203 | 0 | 0 |
| A2 X | coding1 | 2 | 39.695 | 2213.227 | 1990.174 | 223.053 | 0.000 | 0.000 | 0.000 | 25.192 | 0 | 0 |
| A2 X | prose1 | 1 | 39.668 | 2189.186 | 1991.511 | 197.675 | 0.000 | 0.000 | 0.000 | 25.219 | 0 | 0 |
| A2 X | coding1 | 1 | 39.691 | 2213.764 | 1990.368 | 223.395 | 0.000 | 0.000 | 0.000 | 25.200 | 0 | 0 |
| A2 X | prose1 | 0 | 39.587 | 2191.714 | 1995.595 | 196.119 | 0.000 | 0.000 | 0.000 | 25.258 | 0 | 0 |
| A2 X | coding1 | 0 | 39.811 | 2211.507 | 1984.359 | 227.149 | 0.000 | 0.000 | 0.000 | 25.120 | 0 | 0 |
| A2 hold | prose2 | 0 | 61.437 | 2730.281 | 2571.760 | 227.595 | 138.353 | 434.965 | 5.391 | 43.882 | 69 | 125 |
| A2 hold | prose2 | 1 | 63.947 | 2617.547 | 2470.781 | 222.121 | 150.907 | 410.864 | 5.454 | 49.513 | 82 | 138 |
| A2 hold | prose2 | 2 | 61.398 | 2703.882 | 2573.354 | 197.039 | 133.226 | 157.791 | 5.534 | 47.577 | 69 | 141 |
| A2 hold | prose2 | 2 | 62.026 | 2684.135 | 2547.312 | 199.930 | 126.411 | 157.637 | 5.595 | 47.088 | 69 | 140 |
| A2 hold | prose2 | 1 | 64.959 | 2580.317 | 2432.292 | 225.301 | 154.723 | 416.436 | 5.499 | 48.336 | 82 | 136 |
| A2 hold | prose2 | 0 | 61.774 | 2700.762 | 2557.701 | 216.322 | 146.635 | 422.061 | 5.418 | 43.516 | 69 | 125 |
| A X hold | prose2 | 0 | 57.092 | 2906.345 | 2767.461 | 209.850 | 142.151 | 0.097 | 0.000 | 33.219 | 0 | 0 |
| A X hold | prose2 | 1 | 56.105 | 2968.281 | 2816.141 | 220.114 | 136.158 | 0.091 | 0.000 | 33.917 | 0 | 0 |
| A X hold | prose2 | 2 | 56.631 | 2923.404 | 2790.008 | 193.869 | 121.160 | 0.115 | 0.000 | 33.780 | 0 | 0 |
| A X hold | prose2 | 2 | 56.187 | 2938.658 | 2812.041 | 190.172 | 127.329 | 0.086 | 0.000 | 33.981 | 0 | 0 |
| A X hold | prose2 | 1 | 56.101 | 2967.024 | 2816.326 | 219.552 | 137.836 | 0.083 | 0.000 | 33.895 | 0 | 0 |
| A X hold | prose2 | 0 | 57.289 | 2895.999 | 2757.948 | 209.113 | 142.236 | 0.166 | 0.000 | 33.112 | 0 | 0 |
| D2 | coding1 | 0 | 97.629 | 1038.315 | 809.183 | 229.133 | 0.000 | 0.000 | 4.732 | 49.618 | 64 | 68 |
| D2 | prose1 | 0 | 48.499 | 1834.196 | 1628.905 | 205.291 | 0.000 | 0.000 | 4.523 | 37.348 | 41 | 84 |
| D2 | prose1 | 1 | 48.301 | 1837.348 | 1635.565 | 201.783 | 0.000 | 0.000 | 4.528 | 41.030 | 43 | 78 |
| D2 | coding1 | 1 | 91.528 | 1091.977 | 863.124 | 228.853 | 0.000 | 0.000 | 4.707 | 49.534 | 63 | 74 |
| D2 | coding1 | 2 | 97.692 | 1038.867 | 808.662 | 230.205 | 0.000 | 0.000 | 4.722 | 49.550 | 64 | 68 |
| D2 | prose1 | 2 | 57.550 | 1574.605 | 1372.711 | 201.895 | 0.000 | 0.000 | 4.536 | 37.190 | 46 | 71 |
| D2 | coding2 | 0 | 111.639 | 1645.750 | 1415.279 | 343.141 | 225.478 | 37.602 | 6.090 | 65.003 | 125 | 137 |
| D2 | prose2 | 0 | 69.378 | 2479.390 | 2277.368 | 300.985 | 198.150 | 74.501 | 5.443 | 43.251 | 76 | 134 |
| D2 | prose2 | 1 | 65.252 | 2623.383 | 2421.398 | 300.407 | 196.986 | 119.025 | 5.499 | 45.485 | 74 | 133 |
| D2 | coding2 | 1 | 128.030 | 1462.882 | 1234.086 | 341.548 | 225.693 | 0.111 | 5.381 | 57.962 | 126 | 136 |
| D2 | coding2 | 2 | 128.210 | 1462.705 | 1232.358 | 342.623 | 224.687 | 0.054 | 5.536 | 57.789 | 126 | 136 |
| D2 | prose2 | 2 | 68.629 | 2504.539 | 2302.218 | 300.574 | 196.720 | 32.058 | 5.491 | 44.900 | 76 | 123 |
| D2 | prose2 | 2 | 65.792 | 2603.739 | 2401.507 | 300.230 | 196.156 | 32.318 | 5.506 | 47.294 | 76 | 128 |
| D2 | coding2 | 2 | 127.845 | 1465.797 | 1235.868 | 342.668 | 225.695 | 0.163 | 5.500 | 57.874 | 126 | 136 |
| D2 | prose2 | 1 | 65.374 | 2619.102 | 2416.852 | 300.603 | 196.923 | 119.198 | 5.485 | 45.398 | 74 | 133 |
| D2 | coding2 | 1 | 128.032 | 1467.073 | 1234.065 | 345.192 | 224.456 | 0.068 | 5.396 | 57.940 | 126 | 136 |
| D2 | prose2 | 0 | 69.102 | 2487.889 | 2286.485 | 300.039 | 197.345 | 74.804 | 5.385 | 43.498 | 76 | 133 |
| D2 | coding2 | 0 | 111.343 | 1649.103 | 1419.032 | 342.382 | 224.840 | 38.101 | 5.810 | 65.515 | 125 | 137 |
| D2 | prose1 | 2 | 53.210 | 1686.442 | 1484.693 | 201.749 | 0.000 | 0.000 | 4.545 | 41.998 | 47 | 73 |
| D2 | coding1 | 2 | 98.602 | 1030.903 | 801.204 | 229.699 | 0.000 | 0.000 | 4.694 | 49.047 | 64 | 68 |
| D2 | prose1 | 1 | 52.954 | 1693.946 | 1491.869 | 202.077 | 0.000 | 0.000 | 4.533 | 37.038 | 43 | 76 |
| D2 | coding1 | 1 | 91.097 | 1096.596 | 867.204 | 229.392 | 0.000 | 0.000 | 4.695 | 49.862 | 63 | 74 |
| D2 | prose1 | 0 | 48.615 | 1826.829 | 1625.015 | 201.814 | 0.000 | 0.000 | 4.518 | 37.252 | 41 | 84 |
| D2 | coding1 | 0 | 98.462 | 1030.857 | 802.342 | 228.515 | 0.000 | 0.000 | 4.701 | 49.100 | 64 | 68 |
| D2 hold | prose2 | 0 | 60.091 | 2782.047 | 2629.325 | 221.506 | 137.780 | 456.528 | 5.370 | 42.319 | 64 | 113 |
| D2 hold | prose2 | 1 | 65.975 | 2551.104 | 2394.833 | 226.947 | 141.547 | 374.107 | 5.441 | 46.283 | 79 | 120 |
| D2 hold | prose2 | 2 | 62.845 | 2644.899 | 2514.124 | 196.755 | 132.037 | 120.895 | 5.503 | 45.017 | 66 | 117 |
| D2 hold | prose2 | 2 | 60.917 | 2730.411 | 2593.706 | 200.324 | 127.308 | 193.895 | 5.532 | 46.022 | 66 | 118 |
| D2 hold | prose2 | 1 | 65.746 | 2558.816 | 2403.184 | 228.720 | 146.320 | 379.884 | 5.451 | 46.296 | 79 | 121 |
| D2 hold | prose2 | 0 | 59.793 | 2785.505 | 2642.431 | 216.567 | 147.090 | 456.347 | 5.396 | 42.373 | 64 | 113 |

## Earlier controls and regression history

[opt-20261215T015759Z/results.json](opt-20261215T015759Z/results.json) and [bench-20261215T013747Z/comparison.json](bench-20261215T013747Z/comparison.json) contain the raw paths, hashes and protocol. Stock = StrixFold, Loom = previous Loom, New = pre-compact 1214. Stock and previous Loom are historical Strix1/2, different checkpoint and machines. Compact = deployed 1214 on Strix4/3 before this test. N = no proposer loaded, X = resident bypass, D = DSpark. No cross-checkpoint token parity assumed.

### Earlier aggregate decode (tok/s)

| Source | C1 code | C1 prose | C2 code | C2 prose |
|---|---:|---:|---:|---:|
| StockN | 33.189 | 32.810 | 58.035 | 52.004 |
| StockD | 90.099 | 47.420 | 106.083 | 72.927 |
| LoomN | 40.852 | 40.075 | 65.999 | 59.439 |
| LoomD | 97.203 | 52.115 | 131.905 | 77.552 |
| NewN | 38.449 | 38.328 | 63.241 | 57.150 |
| NewD | 95.509 | 47.851 | 126.075 | 65.149 |
| Compact N | 39.636 | 39.659 | 64.330 | 58.502 |
| Compact X | 39.651 | 39.648 | 64.393 | 58.607 |
| Compact D | 97.651 | 49.316 | 129.162 | 68.032 |

### Earlier draft quality

| Source | Cell | Draft ms | Verify ms | Accepted % | First rejects/pass % | Committed/round | Accepted/draft s | TTFT ms | Skew ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| StockD | coding1 | 5.158 | 53.805 | 90.164 | 0.000 | 5.326 | 838.660 | 240.590 | 0.000 |
| StockD | prose1 | 4.992 | 41.023 | 59.174 | 30.000 | 2.173 | 234.910 | 212.186 | 0.000 |
| StockD | coding2 | 6.424 | 68.944 | 95.443 | 3.090 | 4.887 | 605.010 | 359.839 | 235.980 |
| StockD | prose2 | 6.128 | 50.163 | 64.225 | 24.290 | 2.241 | 202.440 | 314.637 | 206.966 |
| LoomD | coding1 | 4.990 | 49.558 | 91.469 | 0.000 | 5.386 | 878.970 | 229.968 | 0.000 |
| LoomD | prose1 | 4.916 | 38.418 | 58.427 | 30.280 | 2.193 | 242.620 | 203.184 | 0.000 |
| LoomD | coding2 | 5.660 | 59.475 | 96.970 | 0.000 | 5.267 | 753.760 | 341.306 | 223.890 |
| LoomD | prose2 | 5.744 | 46.512 | 63.956 | 24.290 | 2.243 | 216.400 | 302.042 | 198.397 |
| NewD | coding1 | 4.732 | 52.235 | 91.211 | 5.560 | 5.267 | 901.640 | 229.514 | 0.000 |
| NewD | prose1 | 4.587 | 39.940 | 56.481 | 32.760 | 2.052 | 229.290 | 202.845 | 0.000 |
| NewD | coding2 | 5.536 | 60.663 | 92.186 | 6.220 | 4.912 | 706.670 | 341.012 | 224.573 |
| NewD | prose2 | 5.580 | 49.783 | 52.597 | 31.910 | 2.034 | 185.310 | 299.498 | 196.871 |
| Compact D | coding1 | 4.648 | 49.543 | 91.429 | 6.670 | 5.267 | 917.930 | 229.241 | 0.000 |
| Compact D | prose1 | 4.544 | 35.993 | 58.234 | 32.760 | 2.052 | 231.450 | 201.107 | 0.000 |
| Compact D | coding2 | 5.380 | 57.656 | 92.647 | 6.250 | 4.938 | 731.870 | 340.522 | 224.151 |
| Compact D | prose2 | 5.527 | 47.246 | 53.070 | 32.070 | 2.021 | 184.760 | 300.145 | 196.952 |

### Prefill and long decode — previously measured, no extrapolation to 512K

DS41 EXL3 v1. Greedy chat, thinking and cache off, 2 x 524288 (524270 usable). Six batches/cell at 80 generated tokens/stream, warmups excluded, measured from first content to last DONE, first token per client excluded. 2K/8K native: warmed B0/NX only; 16K/64K native n=1. DSpark 2K/8K/16K n=1, 64K n=2; NewP supplementary warmed DSpark n=2. 64K includes 48-token tail, prefill uses TTFT. Shared cost per participating stream, not physical launch count. Widths keyed by stream window, not batch. GBPS is avg RDMA Gbit/s/dir across entire request. Deltas compare different weights and pairs; not a controlled kernel experiment. Compact D uses the warm 2K/8K series; a single 65,539-input sample is descriptive only. Short prefill controls use one output token; long rows include a decode tail. Timings are client-side.

| Source | Input | n | TTFT ms | Prompt tok/s | Tail tok/s | Draft ms | Verify ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| StockN | pf2048 | 3 | 1185.243 | 1727.568 | — | — | — |
| StockN | pf8192 | 3 | 4275.527 | 1915.939 | — | — | — |
| StockN | pf16384 | 1 | 9211.272 | 1778.654 | — | — | — |
| StockN | long65536 | 1 | 41817.979 | 1567.245 | 31.914 | — | 31.325 |
| StockD | pf2048 | 1 | 1557.765 | 1314.540 | — | 5.254 | — |
| StockD | pf8192 | 1 | 4852.358 | 1688.180 | — | 6.173 | — |
| StockD | pf16384 | 1 | 9022.350 | 1815.897 | — | 4.953 | — |
| StockD | long65536 | 2 | 45889.014 | 1445.105 | 39.470 | 5.041 | 49.585 |
| StockD | long65536bypass | 1 | 41030.271 | 1597.333 | 25.476 | — | 39.251 |
| LoomN | pf2048 | 3 | 1093.456 | 1872.617 | — | — | — |
| LoomN | pf8192 | 3 | 3951.791 | 2072.915 | — | — | — |
| LoomN | pf16384 | 1 | 12516.042 | 1309.022 | — | — | — |
| LoomN | long65536 | 1 | 36797.107 | 1781.091 | 36.825 | — | 27.152 |
| LoomD | pf2048 | 1 | 1390.430 | 1472.731 | — | 4.683 | — |
| LoomD | pf8192 | 1 | 4196.042 | 1952.252 | — | 4.818 | — |
| LoomD | pf16384 | 1 | 8208.608 | 1995.927 | — | 4.815 | — |
| LoomD | long65536 | 2 | 41148.119 | 1609.088 | 39.688 | 5.315 | 51.559 |
| LoomD | long65536bypass | 1 | 40399.734 | 1622.263 | 36.043 | — | 27.744 |
| NewN | pf2048 | 3 | 1143.399 | 1790.657 | — | — | — |
| NewN | pf8192 | 3 | 4195.569 | 1952.413 | — | — | — |
| NewN | pf16384 | 1 | 8353.180 | 1961.370 | — | — | — |
| NewN | long65536 | 1 | 33740.966 | 1942.416 | 36.486 | — | 27.386 |
| NewD | pf2048 | 1 | 5010.882 | 408.698 | — | 4.495 | — |
| NewD | pf8192 | 1 | 12271.573 | 667.548 | — | 4.634 | — |
| NewD | pf16384 | 1 | 10033.695 | 1632.869 | — | 4.606 | — |
| NewD | long65536 | 2 | 35835.830 | 1834.424 | 50.067 | 4.736 | 49.078 |
| NewD | long65536bypass | 1 | 34123.087 | 1920.665 | 36.752 | — | 27.193 |
| Compact D | pf2048 | 6 | 1154.098 | 1774.246 | — | 4.503 | — |
| Compact D | pf8192 | 6 | 4161.052 | 1968.555 | — | 4.623 | — |
| Compact D | long65536 | 1 | 38484.801 | 1702.984 | 45.036 | 4.797 | 50.273 |

### Prior schedule trials (three batches per short cell, exploratory)

| Arm | C1 code | C1 prose | C2 code | C2 prose |
|---|---:|---:|---:|---:|
| base | 94.790 | 47.276 | 125.937 | 64.949 |
| inline | 95.773 | 48.269 | 126.154 | 66.372 |
| priced | 96.936 | 47.456 | 113.159 | 66.184 |

The global price replacement was rejected. Split wide LO=5: increased VGPR gate/down 202/203 to 230/231; 512 mixed frames delayed second request; 1024 selected. Mixed admission below is a separate prefill-under-decode test; smaller gaps can cost admission time.

| Arm | Mode | n | Max gap s | Admission s | Existing stream s |
|---|---:|---:|---:|---:|---:|
| basemix | nmixed | 2 | 1.177 | 1.177 | 3.424 |
| basemix | dmixed | 2 | 1.190 | 1.244 | 3.067 |
| inlinemix | nmixed | 3 | 0.513 | 1.594 | 3.700 |
| inlinemix | dmixed | 3 | 0.531 | 1.644 | 3.330 |
| pricedmix | nmixed | 3 | 0.727 | 1.306 | 3.464 |
| pricedmix | dmixed | 3 | 0.739 | 1.325 | 3.069 |
| qmix | nmixed | 3 | 0.735 | 1.309 | 3.456 |
| qmix | dmixed | 3 | 0.745 | 1.334 | 3.087 |

### Earlier streaming traces

| Mode | Prompt | Tokens | TTFT ms | P95 gap ms | Max gap ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| nsolo | 37 | 80 | 200.500 | 26.160 | 31.700 | 38.440 |
| npair | 37 | 80 | 195.900 | 33.830 | 219.900 | 29.030 |
| npair | 37 | 80 | 387.200 | 33.830 | 39.400 | 31.220 |
| nmixed | 37 | 80 | 196.800 | 26.130 | 1163.700 | 24.770 |
| nmixed | 2048 | 1 | 1162.600 | 0 | 0 | 0.000 |
| nsolo | 37 | 80 | 194.700 | 26.220 | 31.300 | 38.510 |
| dsolo | 37 | 80 | 272.200 | 55.680 | 61.800 | 45.920 |
| dpair | 37 | 80 | 201.600 | 65.770 | 244.900 | 34.710 |
| dpair | 37 | 80 | 398.100 | 62.680 | 68.200 | 35.550 |
| dmixed | 37 | 80 | 200.900 | 53.590 | 1551.400 | 25.050 |
| dmixed | 2048 | 1 | 1550.600 | 0 | 0 | 0.000 |
| dsolo | 37 | 80 | 200.500 | 51.060 | 54.100 | 48.080 |
| dlong | 65539 | 12 | 39417.100 | 71.170 | 80.900 | 32.510 |
| nlong | 65539 | 12 | 34565.300 | 35.160 | 42.500 | 35.320 |
| dlong | 65539 | 12 | 35154.500 | 68.390 | 68.700 | 31.820 |

### Historical fabric and kernel controls

RDMA microbenchmarks, not model throughput. Keys as stored in the original comparison. The historical 8K DSpark prefill trace also recorded a 3,306 ms prompt-Engram gather stall on rank 1 (layer 1, 6,291,456 bytes); not subtracted from any measurements.

| Payload B | Old µs | New µs |
|---|---:|---:|
| 64 | 2.660 | 2.660 |
| 20480 | 9.150 | 9.150 |
| 122880 | 26.260 | 26.430 |
| 258560 | 48.940 | 48.950 |

| Transfer tuple | Old Gbit/s | New Gbit/s |
|---|---:|---:|
| (20480, 1, True) | 30.060 | 30.160 |
| (20480, 16, True) | 93.670 | 93.660 |
| (122880, 1, True) | 67.630 | 69.510 |
| (4194304, 1, True) | 93.200 | 93.220 |
| (20971520, 1, True) | 91.470 | 91.450 |
| (20971520, 1, False) | 46.010 | 46.010 |

Prior projection and MoE microbenchmarks. Delta = (first / second − 1) × 100; these are not whole-round gains.

| Head rows | Kit µs | Companion µs | Δ % |
|---|---:|---:|---:|
| 5 | 1190.320 | 1222.070 | -2.570 |
| 6 | 1189.210 | 1220.910 | -2.580 |
| 7 | 1190.580 | 1219.520 | -2.410 |
| 8 | 1198.970 | 1219.760 | -1.680 |
| 9 | 1429.870 | 1220.030 | 17.290 |
| 10 | 1433.190 | 1221.090 | 17.360 |
| 11 | 1440.490 | 1224.630 | 17.740 |
| 12 | 1446.390 | 1230.240 | 17.530 |

| MoE case | Wide µs | Mid µs | Δ % |
|---|---:|---:|---:|
| (4, 5) | 502.465 | 499.884 | 0.516 |
| (4, 6) | 573.729 | 575.765 | -0.354 |
| (4, 7) | 650.241 | 646.679 | 0.551 |
| (4, 8) | 721.223 | 720.439 | 0.109 |
| (5, 5) | 548.106 | 549.828 | -0.313 |
| (5, 6) | 628.416 | 630.801 | -0.378 |
| (5, 7) | 707.286 | 705.552 | 0.246 |
| (5, 8) | 779.940 | 780.331 | -0.050 |
| (6, 5) | 611.647 | 613.880 | -0.364 |
| (6, 6) | 701.862 | 703.353 | -0.212 |
| (6, 7) | 789.388 | 793.790 | -0.555 |
| (6, 8) | 886.481 | 889.904 | -0.385 |

## Historical phase clocks and per-layer breakdown

Source: [bench-20261215T013747Z/comparison.json](bench-20261215T013747Z/comparison.json), before the compact-path changes. These are measurements of the same checkpoint, **not** per-layer clocks for the new scheduler. tf-dsv41-lanes --profile 1 TF_DS_CLOCK_MARKS=1 measures graph execution with additional clock kernels and synchronizations. 512 clocks truncate tail: 38/40 attention+MoE gather pairs, not complete request or pure network time. --profile 2 TF_DS_CLOCK_MARKS=2: eager, 40 layer times, prefill phases average over 10 chunks incl. 2 short prompts; overlap disabled. Separate from client performance. Clocks and nested subphases overlap; do not sum the columns. Zero is recorded zero, — is unreported.

### Profile runs

| Mode | Rank | Load s | Rounds | Enqueue ms | Forward ms | Engram hash ms | Engram read ms | Decode ms | Upload ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native_graph | 0 | 52.700 | 158 | 1.210 | 29.680 | 0.000 | 0.445 | 0.011 | 0.039 |
| native_graph | 1 | 52.700 | 158 | 2.520 | 29.660 | 0.001 | 1.878 | — | — |
| dspark_graph | 0 | 57.300 | 32 | 5.140 | 61.950 | 0.002 | 3.275 | 0.067 | 0.048 |
| dspark_graph | 1 | — | 32 | 5.010 | 61.950 | 0.002 | 3.010 | — | — |
| dspark_eager | 0 | 56.700 | 55 | 6.630 | 42.050 | 0.001 | 1.943 | 0.015 | 0.035 |
| dspark_eager | 1 | 56.700 | 55 | 8.290 | 42.040 | 0.001 | 2.910 | — | — |

| Head mean | Rows | Step ms | Send ms | Absorb ms | Logits ms | Sample ms | Passes | Clients/pass | Draft ms | Prefills | Prefill ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native_graph | 1.000 | 29.750 | 0.011 | 0.000 | 0.050 | 0.000 | 0 | 0.000 | 0.000 | 2 | 210.500 |
| dspark_graph | 10.500 | 67.640 | 0.009 | 0.410 | 0.080 | 0.000 | 34 | 1.880 | 8.680 | 4 | 228.500 |
| dspark_eager | 3.560 | 47.000 | 0.009 | 0.280 | 0.080 | 0.000 | 56 | 1.000 | 5.150 | 3 | 2942.300 |

| Run / request | Input | Prefill s | Reply | Rounds | Generation s |
|---|---:|---:|---:|---:|---:|
| native_graph / coding-0-0 | 48 | 0.230 | 80 | 79 | 2.750 |
| native_graph / prose-0-0 | 37 | 0.190 | 80 | 79 | 2.370 |
| dspark_graph / coding-0-0 | 48 | 0.360 | 80 | 16 | 1.720 |
| dspark_graph / coding-0-1 | 48 | 0.240 | 80 | 16 | 1.360 |
| dspark_graph / coding-2-0 | 48 | 0.220 | 80 | 16 | 1.490 |
| dspark_graph / coding-2-1 | 48 | 0.230 | 80 | 16 | 1.270 |
| dspark_eager / pf8192-0-0 | 8192 | 8.440 | 1 | 0 | 8.730 |
| dspark_eager / coding-0-0 | 48 | 0.230 | 80 | 15 | 1.090 |
| dspark_eager / prose-0-0 | 37 | 0.200 | 80 | 40 | 1.930 |

### Graph execution: mean µs per round (calls per round in parentheses)

| Phase | Native r0 | Native r1 | DSpark r0 | DSpark r1 |
|---|---:|---:|---:|---:|
| start | 12.8 (1) | 16.1 (1) | 190.4 (1) | 242.1 (1) |
| embed | 6.2 (1) | 6.3 (1) | 6.3 (1) | 6.6 (1) |
| engram | 1827.7 (2) | 1518.5 (2) | 2964.5 (2) | 3582.1 (2) |
| mix_attn | 1281.5 (39) | 1285.1 (39) | 1968.2 (39) | 1990.0 (39) |
| attn | 1797.7 (38) | 1795.1 (38) | 2730.7 (38) | 2719.7 (38) |
| gather_a | 3677.1 (38) | 1442.7 (38) | 3849.1 (38) | 3852.8 (38) |
| mix_ffn | 744.6 (38) | 751.2 (38) | 985.5 (38) | 982.3 (38) |
| moe | 8952.4 (38) | 8978.6 (38) | 26625.4 (38) | 26618.5 (38) |
| gather_m | 1630.6 (38) | 1599.7 (38) | 3859.2 (38) | 3844.6 (38) |
| post | 13.5 (2) | 13.8 (2) | 16.0 (2) | 15.6 (2) |
| a_in | 1026.6 (39) | 3213.3 (39) | 1903.1 (39) | 1882.6 (39) |
| a_q | 1855.7 (39) | 1855.5 (39) | 3319.9 (39) | 3296.8 (39) |
| a_idx | 755.7 (39) | 756.1 (39) | 966.5 (39) | 970.4 (39) |
| a_core | 1121.8 (39) | 1116.9 (39) | 2516.1 (39) | 2501.5 (39) |
| a_woa | 1525.1 (39) | 1522.2 (39) | 2348.3 (39) | 2333.1 (39) |
| a_x | 85.0 (38) | 86.0 (38) | 82.8 (38) | 82.8 (38) |
| m_rt | 1013.2 (38) | 1014.1 (38) | 1744.5 (38) | 1760.3 (38) |
| wait | 19.6 (3) | 325.5 (3) | 1271.0 (3) | 657.6 (3) |
| tail | 9.2 (2) | 9.3 (2) | 9.7 (2) | 9.3 (2) |

### Eager timings: decode ms per round, prefill ms per chunk

| Phase | Decode r0 | Prefill r0 | Prefill r1 |
|---|---:|---:|---:|
| start | 0.000 | 0.000 | 0.000 |
| embed | 0.006 | 0.148 | 0.150 |
| engram | 2.272 | 109.486 | 109.586 |
| mix_attn | 1.390 | 75.845 | 210.166 |
| attn | 2.055 | 128.647 | 127.342 |
| gather_a | 2.210 | 242.969 | 63.038 |
| mix_ffn | 0.953 | 17.454 | 17.505 |
| moe | 19.674 | 240.891 | 238.023 |
| gather_m | 2.468 | 64.526 | 113.327 |
| post | 0.054 | 0.000 | 0.000 |
| head | 1.388 | 0.451 | 0.452 |
| a_in | 1.314 | 0.000 | 0.000 |
| a_q | 2.558 | 0.000 | 0.000 |
| a_idx | 0.883 | 0.000 | 0.000 |
| a_core | 1.397 | 0.000 | 0.000 |
| a_woa | 2.051 | 0.000 | 0.000 |
| a_x | 0.100 | 0.000 | 0.000 |
| m_rt | 1.244 | 0.000 | 0.000 |
| m_gu | 0.000 | 0.000 | 0.000 |
| m_x | 0.000 | 0.000 | 0.000 |

| Eager layer / event | r0 µs | r1 µs |
|---|---:|---:|
| L0 | 1140.200 | 1131.500 |
| L1 | 2237.600 | 1926.400 |
| L2 | 1117.400 | 1117.800 |
| L3 | 937.600 | 935.600 |
| L4 | 952.200 | 952.300 |
| L5 | 917.800 | 916.700 |
| L6 | 887.200 | 888.100 |
| L7 | 899.600 | 899.100 |
| L8 | 1044.600 | 1044.400 |
| L9 | 901.200 | 902.800 |
| L10 | 904.400 | 903.700 |
| L11 | 897.800 | 898.200 |
| L12 | 935.800 | 935.400 |
| L13 | 951.400 | 952.000 |
| L14 | 1988.200 | 1987.600 |
| L15 | 1023.000 | 1022.800 |
| L16 | 939.500 | 939.900 |
| L17 | 960.200 | 960.100 |
| L18 | 861.200 | 860.900 |
| L19 | 947.400 | 947.800 |
| L20 | 995.100 | 995.600 |
| L21 | 858.200 | 857.600 |
| L22 | 875.100 | 874.700 |
| L23 | 925.500 | 925.500 |
| L24 | 932.600 | 932.600 |
| L25 | 814.900 | 815.400 |
| L26 | 878.400 | 877.800 |
| L27 | 906.300 | 906.800 |
| L28 | 968.600 | 967.100 |
| L29 | 911.800 | 913.300 |
| L30 | 911.800 | 911.600 |
| L31 | 936.900 | 937.200 |
| L32 | 1054.200 | 1054.400 |
| L33 | 952.800 | 951.600 |
| L34 | 938.100 | 939.000 |
| L35 | 990.300 | 990.200 |
| L36 | 1087.200 | 1087.800 |
| L37 | 969.400 | 968.500 |
| L38 | 988.000 | 987.800 |
| L39 | 998.900 | 999.300 |
| wait | 244.300 | 556.700 |
| tail | 1440.200 | 1440.900 |

### Engram prefill components (ms)

| Mode | Rank | Calls | Rows | Upload | Matmul | Exchange | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| native_graph | 0 | 4 | 0.000 | 0.040 | 2.960 | 2.810 | 0.050 |
| native_graph | 1 | 4 | 0.000 | 0.050 | 3.030 | 1.060 | 0.050 |
| dspark_graph | 0 | 8 | 0.000 | 0.050 | 3.000 | 2.170 | 0.050 |
| dspark_graph | 1 | 8 | 0.000 | 0.040 | 2.970 | 1.060 | 0.050 |
| dspark_eager | 0 | 20 | 0.000 | 0.400 | 17.620 | 26.010 | 1.670 |
| dspark_eager | 1 | 20 | 0.000 | 0.420 | 17.550 | 19.940 | 1.680 |
