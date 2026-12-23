# Engram Fail-Fast Promoted to Production (`:18091`)

Date: 2026-12-23 (UTC). Approved by user after evaluation.

## What was promoted

- **Branch:** `agent/ds41-18091-engram-failfast`
- **Engine source commit:** `75b1c5a7` (`Harden Engram fault fail-fast across TP ranks and make AIO submission transactional`)
- **Base:** clean promoted M2 (`6950db8` lineage) plus Engram fail-fast only. No QW8 kernels, no Looped adapter, no un-promoted host prefill experiments.
- **Binaries installed at canonical paths on both nodes** (`~/loom/deepseek-v4.1-flash-1214-18091/host/zig-out/native-hip/bin/`) and recorded in `B.sha256` on strix4 and strix3:
  - `tensorfold-native` SHA-256: `8690671a4ed35e427de7ee9783798d2e5729323242cc7260ce620f4742908fee`
  - `tf-dsv41-lanes` SHA-256: `02c580ea0c465d4e6133d6cfd3ba4a2856e4e30e1c90ef59621df46129487872`

## Production service and profile

- Unit: `dsv41-1214-loom-ab.service` on strix4, endpoint `http://192.168.88.240:18091`, TP1 on strix3.
- Canonical production profile restored (BeebroxAIDash `l2` `.profiles` overlay removed; unit defaults `TF_DS_ENABLE_TINYERC1=1`, `TF_DS_ENABLE_LOOP_MAX=1`).
- Served model IDs (4, in exact production order):
  1. `dsv41-1214-loom-ab` — L1, proposer `none`, `target_layers_per_round` 40
  2. `dsv41-1214-loom-ab-efficient` — L2, proposer `tiny-erc3`, `target_layers_per_round` 40
  3. `dsv41-1214-loom-ab-wide-t1` — L3, proposer `mixture88-1214-step128-wide-t1`, `target_layers_per_round` 40
  4. `dsv41-1214-loom-ab-max` — L4, proposer `mixture88-1214-step128-t2`, `target_layers_per_round` 52

## Post-promotion verification (all run against live production, 2026-12-23 23:02–23:03 UTC)

- Unit `active`, `/health` `status: ok`, `warming: false`, context `524270`, `max_batch_size: 4`.
- Running `/proc/<pid>/exe` SHA-256 verified on **both** strix4 (`8690671a…`) and strix3 (`02c580ea…`).
- All four model IDs answered `What is 12 * 8?` with `96` and returned exact expected proposer metadata (`L1/none/40`, `L2/tiny-erc3/40`, `L3/...wide-t1/40`, `L4/...t2/52`).
- L1 greedy token-hash parity vs pre-upgrade reference (`pre_upgrade_L1_token_hashes.json`): **33/33 PASS, 0 mismatches** on attempt 1 (raw log: `engram-failfast-2026-12-23/promotion_post_check_20261223.log`).
- Fault-injection behavior proven in pre-promotion loopback A/B: decode Engram `EIO` pair resolution 30.96 s -> 0.94 s, client error 30.27 s -> 0.36 s; cold 64K prefill Engram fault 3.81–6.05 s -> 1.52–2.25 s.

## Promotion script and rollback

- Reproducible scripts (with bounded retry for the transient `FrameTooLong` startup rendezvous race and immediate cleanup of systemd's un-timed `ExecStartPost` health loop on failed attempts):
  - `kit/tools-m1/install_failfast_files.sh`
  - `kit/tools-m1/promote_failfast_body.sh`
- Raw promotion logs on strix4: `/home/cylon_halo4_ai/loom/sched-20261220/m1/ff-promote-20261223T225805Z/` (`PROMOTED_FAILFAST_OK` marker present).
- Stock M2 binaries retained for rollback on both nodes at `~/loom/deepseek-v4.1-flash-1214-18091/host/zig-out/native-hip/bin-stock-m2/` (`8449496b…` / `e9c53358…`) and `~/loom/rollback-pre-failfast-20261223/`.
