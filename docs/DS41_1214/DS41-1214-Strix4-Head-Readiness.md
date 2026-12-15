# DS41 1214 on Strix4 and Strix3: deployment readiness

**Assessment snapshot: 2026-12-14, before the Strix4 OS change.** Use Strix4 as rank 0 (head, API and scheduler) and Strix3 as rank 1 (worker, build and conversion). Keep Strix1/2 serving the independent 1017 reference. This is a prerequisite checklist, not evidence that 1214 is running.

See the [checkpoint migration plan](DS41-1214-EXL3-Loom-Migration.md) for the exact checkpoint revisions, Engram SHA-256 values, code changes and performance estimates, and the [existing TP2 benchmark](../loom/DS41-EXL3-StrixFold-vs-Loom-TP2.md) for the measurement protocol. The old launcher and benchmark client hardcode Strix1/2. Do not run them unmodified against the new pair.

## 1. Head and worker inventory

| Item | Strix4 — head | Strix3 — worker |
|---|---|---|
| Login | `cylon_halo4_ai` | `cylon_halo3_ai` |
| Management LAN | `192.168.88.240` on `enp97s0` | `192.168.88.250` on `enp98s0` |
| Dedicated fabric | `10.10.10.104` | `10.10.10.103` |
| Hardware | MS-S1 MAX, BIOS 1.06, Ryzen AI Max+ 395, 32 threads | Same |
| GPU | Radeon 8060S, gfx1151 | Same |
| Fedora / kernel | 43 / `6.19.14-200.fc43` | 45 / `7.3.4-300.fc45` |
| glibc | 2.42 | 2.44 |
| User ROCm / HIP | 10.0.0 / 7.15 | 10.0.0 / 7.15 |
| GTT / reserved VRAM | 124 GiB / 1 GiB | 124 GiB / 1 GiB |
| GTT occupied | 0.13 GiB | 102.41 GiB |
| Available host RAM | 118.69 GiB | 14.45 GiB |
| Available SSD | ~643 GiB | ~1,287 GiB |
| Soft/hard memlock, user systemd | Unlimited | Unlimited |
| User lingering | Enabled | Enabled |
| FirewallD / SELinux | Active / enforcing | Inactive / enforcing |
| ZRAM / swappiness | 8 GiB / 60 | 8 GiB / 60 |

Memory and free space are snapshots. Check them again after reboot and before each full load. There is no identified BIOS, hardware or storage replacement requirement.

## 2. Prepare before changing Fedora

- [ ] Keep portable source, exact input requirements, original release hashes, user-space tooling and model files in a persistent location. Do not put large files in `/tmp`: both nodes use tmpfs.
- [ ] Preserve the user ROCm installation, its shell and systemd environment, the project sources, SSH host trust, network profiles, and recovery information. Revalidate native libraries on the final system.
- [ ] Before a clean reinstall, back up any data to retain to **independent storage** and verify restoration. `/` and `/home` are Btrfs subvolumes on the same encrypted NVMe partition. Formatting the container loses both. An in-place DNF upgrade and a clean reinstall are different operations.
- [ ] Verify a working LUKS recovery method and local or out-of-band console before any reboot. Preserve a bootable fallback and verified backup. Neither TPM device presence nor installed Clevis packages prove automatic unlock.
- [ ] Coordinate the maintenance window and drain competing jobs. Do not use the GPU lock alone as proof that the devices are free.

## 3. OS, runtime and packages

Strix4 was still on Fedora 43 with only Fedora 43 kernels installed. Its DNF5 provides `system-upgrade` directly. A signed in-place upgrade to Fedora 45 does not require the legacy DNF4 upgrade plugin. Privileged package changes require administrator authorization. Verify the running release and kernel after reboot; the newest Fedora 45 kernel may differ from the exact Strix3 build. Do not change Strix3 merely to match a repository default.

Preserve the following existing kernel settings, then check the *effective* GTT via sysfs and the boot log:

```text
amd_iommu=off amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

Keep `vm.max_map_count=1048576`, `kernel.numa_balancing=0`, unlimited soft/hard memlock and the original StrixFold memory policy for initial comparison. The XDNA SVA errors seen with IOMMU off pertain to the NPU; this is a GPU-only deployment. Check KFD, `/dev/kfd`, `/dev/dri/renderD128`, `/dev/infiniband/uverbs0` and `gfx1151` independently. Retain CPU `amd-pstate-epp` / `balance_performance` and GPU DPM `auto` initially. Test power-policy changes separately.

| Requirement | Strix4 at assessment | Action |
|---|---|---|
| `~/opt/rocm-10.0` including HIP, HSA and AMD Clang | Present; HIP 7.15.26333 | Preserve and explicitly select on both nodes; do not substitute Fedora ROCm |
| `rdma-core`, `libibverbs`, `libibverbs-utils`, mlx5 provider | Version 58 runtime | Update with Fedora, verify `libibverbs.so.1` and device access; Strix3 had version 64 |
| `rdma-core-devel` | Missing | Install after OS change for on-head compilation only; not required for prebuilt serving binaries |
| `perftest`, `ethtool`, `iproute` | Installed | Align perftest versions before link qualification |
| `numactl-libs`, `libaio`, `libdrm`, `rsync`, `jq`, `ssh`, `taskset`, `flock`, `systemd-run` | Runtime tools present | Retain and recheck after OS change |
| `numactl-devel`, `libdrm-devel`, `glibc-devel`, Git | Development dependencies | Retain on build host; head only if compiling locally |
| `uv` and isolated input tools | `uv` present; `~/venvs/tfp-inputs` absent | Match Python 3.13, NumPy 2.3.5, tokenizers 0.22.1 and CPU PyTorch 2.9.0 from the locked requirements; do not copy a live venv between user paths |
| Zig 0.17.0 | Absent on Strix4; installed on Strix3 | Strix3 builds both ranks. Optional on Strix4 |
| DS41 runtime and kits | Not deployed on Strix4 | Supply identical runtime binary hashes, HIP kit, matching auxiliary Triton AOT assets, CPU verifier and versioned launcher on both hosts |

Use the user-specific paths in the shell and user systemd service. Systemd does not expand shell expressions in a literal `Environment=` directive; supply resolved paths there.

```bash
export ROCM_PATH="$HOME/opt/rocm-10.0"
export HIP_PATH="$ROCM_PATH"
export PATH="$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## 4. GPU service ownership

| Host | Unit | Observed state | Before exclusive use |
|---|---|---|---|
| Strix4 | `loom-hy4.service` | Inactive, enabled, wanted by `default.target`, restart on failure | Coordinate suspension of automatic startup for the DS41 window; check again after reboot |
| Strix4 | `halogen-qwen38.service` | Inactive, disabled | Leave inactive |
| Strix3 | `halogen-ciru-crown.service` | Active, disabled at boot; port 8731 | Drain with the owner before GPU qualification. It held ~102 GiB despite an unlocked `/var/tmp/halo-gpu.lock` |

Acquire both GPU locks and check GTT use, host memory, scopes and serving ports. Preserve the existing safety watchdogs and check their ownership and policies before service handover. Record original unit states for rollback. Do not shut down other services simply to prepare files.

## 5. Network and head API

Both hosts reported the same ConnectX network settings: `enp101s0np0`, `rocep101s0` port 1, RoCE v2 IPv4 GID 5, Ethernet MTU 9000, verbs MTU 4096, 100 Gb/s link, firmware `16.35.1012`, PCIe Gen4 ×4. The kernel reports a PCIe ceiling of 63.012 Gb/s per direction before overhead. The 100 Gb/s link rate is not a one-way application throughput result. CRC and RDMA retransmit counters were zero; Strix4 had one PCS symbol error. Monitor counter deltas under load.

**Verified:** Strix4 → Strix3 noninteractive SSH succeeded. Strix3 → `cylon_halo4_ai@strix4` also succeeded. The bare reverse alias on Strix3 selected the wrong username. Use explicit users in orchestration or add per-host SSH aliases with `BatchMode yes`, keepalives and verified host keys. Do not overwrite trust records blindly after a reinstall.

| Purpose | Proposed endpoint or port | Access |
|---|---|---|
| Dashboard API | `http://192.168.88.240:18083/v1` · `dsv41-1214-loom` | Management LAN; allow dashboard `192.168.88.235` and authorized clients only |
| TP control / data | TCP 29741 / 29757 | Dedicated peer addresses only |
| RoCE v2 | UDP 4791 | Dedicated fabric |
| Link calibration | TCP 18851 | Dedicated peers, temporarily |
| SSH | TCP 22 | Authorized operator and peer addresses |

Strix4 also has Wi-Fi. Its `FedoraWorkstation` zone allowed high TCP and UDP ports on all three interfaces. Bind the API to the wired management address and restrict the control plane; do not disable the firewall or expose the model on Wi-Fi. Verify real peer connectivity after network changes. At inspection the proposed serving and calibration ports were free.

### Isolated fabric targets

Only after reserving both hosts, run three matched `ib_write_bw` trials per size/direction and latency tests with the same MTU, GID and queue depth. The following are **historical Strix1/2 references**, not new-pair measurements.

| Test | Reference |
|---|---:|
| 64 B / 20 KiB / 120 KiB write latency | 2.67 / 9.15 / 26.24 µs |
| 20 KiB duplex sum, queue depth 1 / 16 | 30.14 / 93.64 Gb/s |
| 20 MiB one-way / duplex sum | 46.01 / 91.56 Gb/s |

## 6. Storage and isolated deployment

Build both TP2 rank caches on Strix3 and send only rank 0's cache to Strix4. Both hosts require the matching Engram files and the full source checkpoint for the current byte-verification workflow. Use separate 1214 names. Strix4's existing `ds1017-1bae0e10` directory is not an acceptable substitute. Do not delete it as a prerequisite.

| Estimated storage (GiB) | Strix4 | Strix3 |
|---|---:|---:|
| EXL3 core | 198.25 | 198.25 |
| Official 1214 Engram pair | 189.13 | 189.13 |
| Rank 0 cache | 99.89 | 99.89 |
| Rank 1 cache | — | 99.89 |
| Working allowance | 30 | 50 |
| Total | 517.27 | 637.16 |
| Remaining from observed free space | ~126 | ~650 |

Proposed paths: `~/loom/deepseek-v4.1-flash-1214/`, `~/models/tf-port/ds1214-exl3-v3-2.9bpw/`, `~/models/tf-port/ds1214-engram/`, `~/models/tf-port/inputs-tp2-8aa45ea4/` and `~/tfp-1214/` for the deployment, kits, configs and logs. Allow for upgrade caches and Btrfs snapshots before copying large files.

## 7. Initial qualification profile

| Setting | Initial value |
|---|---|
| Rank 0 / rank 1 / master | `strix4` / `strix3` / `10.10.10.104` |
| TP world / sessions / pool | 2 / 2 / 1,048,576 positions |
| Allocated context | 524,288 per slot; record usable tokens and actual populated lengths separately |
| Mode | Text only, native first; then DSpark on and resident bypass |
| Transport | RDMA, IPv4 GID 5, four 20,544 KiB collective slots |
| Memory policy | `MEMORY_LIMIT_GB=110`, `MEMORY_RESERVE_GIB=6`; measure peaks and swap on both ranks |
| Loom | L2 prefetch, strict GPU mode, sparse indexing; prompt RAM and disk caches off for benchmarks |
| CPU affinity | Proxy 6, reserve 7 and SMT siblings 22/23; engine `0-5,8-21,24-31` |

## 8. Go/no-go sequence

1. Establish boot recovery, verify backups and finish Fedora alignment. Check running kernel, GPU memory limits, service ownership, user ROCm and peer connectivity **after** reboot.
2. Install missing OS-specific packages; recreate or verify user tools. Keep old Strix1/2 scripts and the 1017 service untouched. Configure the new launcher, dashboard target and benchmark client exclusively for `.103` and `.104`.
3. Implement 1214 authentication, dense FP16 projection handling, K2=5 kernels, Engram casts, Markov mapping and authoritative prompt encoding. Verify all source and rank-cache bytes on both machines with no skipped checks.
4. Reserve the pair and establish isolated RDMA baselines. Measure matched StrixFold 1214 first if supported, then Loom native, DSpark, two-stream overlap, and populated long contexts up to near 512K per slot. Never claim context performance from allocation alone.
5. Require same-weight token parity and stable native performance. Investigate repeatable native regressions over 3%. Target +20–30% against a matched 1214 StrixFold baseline, not the older 1017 checkpoint.
6. Register the separate dashboard identity only after a streamed completion, both healthy ranks, two usable sessions and the intended DSpark mode have been verified. On failure, drain the new pair and restore its previous service ownership; the reference pair remains independent.
