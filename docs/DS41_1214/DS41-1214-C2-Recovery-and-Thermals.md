# DS41 1214 — Strix3 recovery and two-client admission

15 December 2026 UTC. Strix4 head, Strix3 worker. Production `dsv41-1214-loom`, port `18089`. [Data and raw runs](c2-recovery-20261215T031615Z/results.json) · [candidate patch](c2-20261215T030307Z/partial-admission.patch) · [watchdog log](c2-recovery-20261215T031615Z/watchdog.log) · [Mellanox and storage sensors](c2-recovery-20261215T031615Z/thermal-history.log).

## Temperatures and fabric health

All readings in °C, sampled every two seconds through Linux hwmon. Row values are sampled maxima for that phase, not instantaneous readings at the time of the prior crash. Both `mlx5` sensors map to the live RDMA PCI device `0000:65:00.0` (ConnectX-5, firmware 16.35.1012). `Recorded max` is the hardware high-water register, **not** the maximum observed in this run. Its retention window is unknown. Both NICs report 105°C critical. Test clients stop at 100°C, APU at 90°C, or NVMe composite at 80°C; this is a benchmark cutoff, not a change to system thermal limits.

| Phase | Node | Mellanox °C | Recorded max °C | GPU edge °C | CPU Tctl °C | NVMe composite °C | NVMe sensor 2 °C |
|---|---:|---:|---:|---:|---:|---:|---:|
| Idle | 3 | 94.000 | 99.000 | 32.000 | 33.250 | 31.850 | 79.850 |
| Idle | 4 | 96.000 | 100.000 | 33.000 | 35.250 | 31.850 | 76.850 |
| Control load + mixed | 3 | 95.000 | 99.000 | 75.000 | 71.750 | 56.850 | 79.850 |
| Control load + mixed | 4 | 96.000 | 100.000 | 73.000 | 72.250 | 56.850 | 76.850 |
| Split load + mixed | 3 | 95.000 | 99.000 | 78.000 | 75.125 | 66.850 | 79.850 |
| Split load + mixed | 4 | 96.000 | 100.000 | 74.000 | 74.875 | 57.850 | 76.850 |
| Split paired short | 3 | 94.000 | 99.000 | 77.000 | 74.375 | 37.850 | 79.850 |
| Split paired short | 4 | 96.000 | 100.000 | 78.000 | 75.750 | 42.850 | 76.850 |
| Public reload + paired short | 3 | 95.000 | 99.000 | 73.000 | 71.250 | 56.850 | 79.850 |
| Public reload + paired short | 4 | 97.000 | 100.000 | 74.000 | 72.750 | 57.850 | 76.850 |

The cards are hot even at idle. Improve directed airflow over both heatsinks, check for recirculation and verify fan operation before sustained high-duty tests. High-water marks of 99°C and 100°C leave only 6°C and 5°C to critical. The separate transceiver EEPROM read required elevated access; `module_high_temp` was zero, which does not establish a cable temperature. NVMe sensor 2 was constant throughout sampling, so do not equate it with the varying composite reading. Both NVMe composite warning thresholds are 85.85°C, critical 89.85°C.

Both RoCE links were active at 100 Gbit/s. Physical link-down, symbol, CRC, link integrity and temperature-event counters were zero at inspection. RoCE packet sequence and retransmit counters are separate from physical faults. The per-window counters below are measured deltas summed over both hosts during the concurrent short controls, not since-boot totals.

| Arm | Mode | Seq errors | Retransmits | ACK timeouts | CNP handled |
|---|---:|---:|---:|---:|---:|
| trialshort | Q | 7 | 2 | 0 | 16 |
| trialshort | X | 0 | 0 | 0 | 0 |
| publicshort | Q | 10 | 0 | 0 | 20 |
| publicshort | X | 0 | 0 | 0 | 0 |

## Why the platform rebooted

The FCH hardware watchdog was deliberately released by `halogen-wedge-watch.service`, not the disabled `halogen-gpu-watchdog.timer`. The logged trigger was six consecutive observations of the blocked AMDGPU reset worker in `dm_suspend`. Old model probe ports are no longer listening. They do not independently trigger a reboot and were not the recorded trigger. Both watchdogs were left unchanged.

| UTC | Evidence |
|---|---:|
| 03:05:18 | Worker finished loading the AIO experiment. |
| 03:05:34.118 | Strix3 kernel: SMU did not respond, metrics export failed. |
| 03:05:46.765 | First concurrent warmup prompt, 12.65 s after the first SMU warning. |
| 03:06:16.771 | Head timed out on RDMA gather 16161: missing peer write, prompt attention layer 0. |
| 03:06:22–35 | GPU MES queue operations failed. Driver began a GPU reset; no completed recovery in the previous boot. |
| 03:07:51–03:09:31 | Six watchdog detections of the blocked reset worker, 20 s apart; watchdog released at 03:09:31. |
| 03:10:45 | First journal timestamp in the new Strix3 boot. |

**The initiating fault remains unresolved.** There was no recorded thermal trip, OOM, or Mellanox link failure in the examined kernel interval. No time-aligned NIC temperature exists for the initial hang. The RDMA timeout followed the GPU firmware warnings, not vice versa. AIO was enabled on the failed run, but timing alone cannot establish that it caused the hang. The scheduler patch was not present then. This recovery test used buffered Engram reads throughout.

## Mixed request test

Both modes use a resident DSpark head. D = enabled; X = bypass, not a fully unloaded head. The existing stream generates 80 tokens; at its third content event the second client submits a 1,769-, 1,895- or 1,942-token prompt for 24 tokens. Six batches per mode per arm in mirrored order; no prompt cache. Production control used the LAN and candidate used a forwarded loopback connection. Each arm includes its first request, including the cold outlier. Positive changes in time are worse.

The candidate permits a competing decoder to run between a 1,024-row slice and a final partial frame of at least 512 rows, without splitting through replay. It leaves solo, image, cut-in and saved-state geometry alone. Only partial blocks were changed. It passed the host build and 24,576 length/slice cases, then the actual paired test. `make ranks` built the candidate with the same pinned `ds41.hsaco` and `decode.hsaco` as production.

| Mode | Arm | Max stream gap ms | New TTFT ms | New server prefill ms | New total ms | Pair total ms | Overlap after TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | base | 1204.780 | 1179.480 | 1142.550 | 1745.720 | 3146.540 | 547.180 |
| D | split | 747.920 | 1322.550 | 1285.630 | 1902.400 | 3267.050 | 560.410 |
| X | base | 1158.930 | 1147.060 | 1121.850 | 1949.820 | 3534.530 | 799.000 |
| X | split | 707.240 | 1276.540 | 1251.300 | 2082.710 | 3656.840 | 801.850 |

| Mode | Metric | Median paired Δ % | Faster of 6 |
|---|---:|---:|---:|
| D | pause_ms | -37.820 | 6 |
| D | ttft_ms | 12.160 | 1 |
| D | primary_ms | 3.420 | 1 |
| D | pair_ms | 3.420 | 1 |
| D | secondary_ms | 8.860 | 1 |
| X | pause_ms | -39.390 | 6 |
| X | ttft_ms | 11.960 | 0 |
| X | primary_ms | 3.640 | 0 |
| X | pair_ms | 3.640 | 0 |
| X | secondary_ms | 7.240 | 0 |

**Decision: keep production unchanged.** All twelve active streams had shorter worst pauses, but the second client paid more for admission and pair completion slowed by 3.83% with DSpark and 3.46% in native bypass. This fails the native non-regression guard. All 48 mixed replies (2,496 output IDs including controls) matched for the same prompts across both settings and both modes. The next optimization needs to reduce inter-slice overhead, not just decrease the chunk size.

| Mode | Input | Base gap ms | Split gap ms | Base TTFT ms | Split TTFT ms | Base wall ms | Split wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 1769 | 1797.380 | 755.360 | 1772.510 | 1396.760 | 3831.040 | 3454.710 |
| X | 1895 | 1184.990 | 707.880 | 1170.660 | 1273.370 | 3564.640 | 3683.460 |
| D | 1942 | 1232.110 | 763.000 | 1209.090 | 1336.750 | 3203.460 | 3270.470 |
| X | 1769 | 1079.870 | 649.920 | 1069.930 | 1227.920 | 3447.230 | 3591.190 |
| D | 1895 | 1180.780 | 740.470 | 1154.120 | 1310.960 | 3096.980 | 3319.810 |
| X | 1942 | 1202.130 | 732.860 | 1192.160 | 1307.340 | 3572.840 | 3670.790 |
| X | 1942 | 1201.580 | 737.790 | 1191.830 | 1311.190 | 3573.330 | 3673.540 |
| D | 1895 | 1163.070 | 738.260 | 1138.590 | 1296.590 | 3074.880 | 3240.940 |
| X | 1769 | 1077.400 | 649.190 | 1067.430 | 1224.720 | 3448.820 | 3586.580 |
| D | 1942 | 1228.790 | 767.230 | 1204.840 | 1334.140 | 3196.100 | 3263.620 |
| X | 1895 | 1132.880 | 706.610 | 1123.460 | 1279.700 | 3504.420 | 3642.880 |
| D | 1769 | 1107.760 | 680.070 | 1084.950 | 1255.060 | 3021.630 | 3164.770 |

## Two simultaneous short requests

Six batches per cell, greedy 80 output tokens each; coding and prose in the established DS41 v1 order. Q = DSpark, X = resident bypass. Aggregate rate from earliest first token to final completion, excluding one token per client. Trialshort = candidate, publicshort = original restored configuration. Short prompts do not invoke the new partial-block split. All 96 measured replies (7,680 IDs) matched across arms, including against a separate prior bypass reference for the same prompts. The fresh mixed and short tests together cover 144 replies and 10,176 IDs, excluding warmups.

| Arm | Mode | Cell | tok/s | Client tok/s | First skew ms | TTFT ms | Verify ms | Draft ms | RDMA Gbit/s/dir |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trialshort | Q | coding2 | 129.144 | 70.185 | 225.346 | 342.130 | 58.144 | 5.414 | 2.834 |
| trialshort | Q | prose2 | 68.003 | 36.340 | 197.731 | 300.173 | 47.625 | 5.524 | 1.976 |
| trialshort | X | coding2 | 64.460 | 33.811 | 220.214 | 334.504 | 28.233 | 0.000 | 1.426 |
| trialshort | X | prose2 | 58.657 | 29.942 | 191.820 | 292.160 | 31.918 | 0.000 | 1.206 |
| publicshort | Q | coding2 | 129.136 | 71.401 | 224.329 | 340.863 | 57.487 | 5.379 | 2.835 |
| publicshort | Q | prose2 | 68.017 | 35.869 | 196.662 | 298.945 | 47.421 | 5.496 | 1.976 |
| publicshort | X | coding2 | 64.560 | 33.865 | 219.697 | 333.063 | 28.194 | 0.000 | 1.428 |
| publicshort | X | prose2 | 58.165 | 29.600 | 192.376 | 292.206 | 32.707 | 0.000 | 1.197 |

The deployed serving files and both original binaries passed their SHA checks; no changes made to watchdogs, kernel settings, cooling or GPU clocks. Candidate build: `make ranks` 10/10 steps. Final public smoke: `/health` OK, `/v1/models` contains `dsv41-1214-loom`, 24 output tokens matched the reference prefix, 19 drafts and 18 accepted. No new SMU, GPU-reset or NIC error messages in the kernel filters during this test. No 512K occupancy or soak claim.
