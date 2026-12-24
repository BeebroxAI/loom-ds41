#!/usr/bin/env bash
# Optional host NVMe tweaks for Engram external tables.
# In-process SSD optimizations (128-reader pool, RowSet protection, scale warming,
# L2 read-ahead overlap) need NO root and are handled inside the runtime.
# This script only manages optional sysfs queue settings that require root.
set -euo pipefail
DEV=${DEV:-nvme0n1}
READAHEAD_KB=${READAHEAD_KB:-128}
SYS=/sys/block/$DEV/queue
mode=${1:---print}
[[ -d $SYS ]] || { echo "device $SYS not found (set DEV=...)" >&2; exit 2; }
show() {
  echo "$DEV/queue: scheduler=$(cat $SYS/scheduler) read_ahead_kb=$(cat $SYS/read_ahead_kb) nr_requests=$(cat $SYS/nr_requests)"
}
case "$mode" in
  --print) show ;;
  --apply)
    if [[ $(id -u) -ne 0 ]]; then echo "run as root (sudo $0 --apply), or use --print" >&2; exit 1; fi
    # Keep none scheduler if available (already default on our Strix Halo hosts).
    if grep -q '\[none\]\|none' $SYS/scheduler; then echo none > $SYS/scheduler 2>/dev/null || true; fi
    echo "$READAHEAD_KB" > $SYS/read_ahead_kb
    show
    ;;
  *) echo "usage: $0 [--print|--apply]  (DEV=nvme0n1 READAHEAD_KB=128)"; exit 2 ;;
esac
