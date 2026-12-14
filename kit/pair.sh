#!/usr/bin/env bash
# Run from strix1. No argument: inspect both machines, without running either binary.
# Sync only the fork binaries (after building), then ./pair.sh --serve in the foreground:
# --serve-compact: exchange block winners instead of logits on unconstrained greedy decode.
# TF_DS_DSPARK=1 ./pair.sh --serve  # load DSpark on both ranks; request draft:false to bypass
# TF_DS_LONG=1 ./pair.sh --serve  # 512K pool and context, exact sparse prompt and parallel top-k
# TF_DS_LONG=1 TF_DS_STREAMS=2 ./pair.sh --dry-run  # two 512K sessions, 1M pool
# With DSpark, TF_DS_POLICY=trace|calibrate|suffix|auto (default off).
# For sampled requests set draft_temperature to a multiplier of temperature.
# TF_DS_HC_INLINE=1 ./pair.sh --serve  # two-launch residual mix; also works with --serve-compact
# TF_DS_STABLE_GTT=1 ./pair.sh --serve  # avoid movable ROCr allocations on the Strix1 workstation
# TF_DS_SCALE_WARM=1 ./pair.sh --serve  # trade launch I/O for fewer cold first-layer Engram misses
#   cd ~/loom/deepseek-v4.1-flash/host/zig-out/native-hip/bin
#   rsync -a --mkpath tensorfold-native tf-dsv41-lanes strix2:loom/deepseek-v4.1-flash/host/zig-out/native-hip/bin/
set -euo pipefail

prepare() {
    local host=strix1 deploy=$HOME/tfp/deploy/0145d7f1e594
    [[ $1 == 0 ]] && host=strix2
    TF_SERVE_CONF=$HOME/tfp/run/conf/serve.conf
    source "$deploy/tools/dsv41-hip/serve_lib.sh"
    [[ $(hostname -s) == "$host" ]] || die "rank $1 requires $host"
    # Pin the two boxes' original RDMA configuration before sourcing it. Never
    # invoke first_light, its run management or the deployment's executables.
    local config=aba48446edfff8b4d4fe1b633413574dff5124a4f9bfda875249da56458d212c
    printf '%s  %s\n' "$config" "$TF_SERVE_CONF" | sha256sum --quiet -c - || die "$host: unexpected serve.conf"
    serve_load "$1"
    [[ $DEPLOY_DIR == "$deploy" && $COLL_KIND == rdma ]] || die "$host: wrong deployment or transport"
    CONTEXT=8192 STREAMS=$streams PARALLEL=$streams MAX_TOKENS=256
    DRAFTS=$dspark DRAFT_BYPASS_AT=0 MODALITIES=text MAX_IMAGES= MAX_IMAGE_TOKENS=
    FILL_IMAGES=0 IMAGE_MEMO=0 IMAGE_ROWS_CACHE_MIB=0 IMAGE_ROWS_BUDGET_MIB=0 TOWER_SLICE_MS=0
    PROMPT_CACHE_GIB=0 PROMPT_DISK_GIB=0 GPU_STRICT=1
    # Overlap immutable weight reads with the previous layer's gathers.
    # serve_env also enables HIP's concurrent graph segment scheduler.
    L2_PREFETCH=1
    # Inline mode pairs the residual update with the mix, then Sinkhorn
    # with collapse/RMSNorm. Both ranks must advertise the same plan.
    HC_INLINE=$inline_hc
    SERVE_HOST=127.0.0.1 SERVE_PORT=18141 SERVE_NAME=dsv41-loom TP_PORT=29741
    if [[ $interactive == 1 ]]; then
        SERVE_HOST=192.168.88.252 SERVE_PORT=18083 TP_PORT=29743
        CONTEXT=262144 MAX_TOKENS=32768 TOP_K_MAX=40
    fi
    if [[ $long == 1 ]]; then
        CONTEXT=524288
    fi
    POOL=$((CONTEXT * STREAMS))
    # One 1,024 x 5,120 fp32 activation plus the RDMA trailer per slot.
    COLL_SLOT_KIB=20544
    if [[ $long == 1 && $dspark == 1 && $streams == 2 ]]; then
        # Include the 25 MiB Engram transfer, not just the 20 MiB activations.
        COLL_SLOT_KIB=25664
        # Combined forward + draft ms. Keep narrow-window price ratios for
        # prose; price the shared 7+ row windows at Loom's measured slope.
        ROUND_MS=32.7,39.7,45.7,51.1,54.0,55.8,60.0,64.0,68.2,72.0,75.8,79.2,83.0,86.8,90.6,94.4
    fi
    serve_check  # verified rank cache, bundle manifest, both kits, RoCE device/GID and memlock
    local kit=43c0b892b3395ef42eb71b90edceedb289e2a530acb69a4eca4b7ddf51d33f5b
    printf '%s  %s\n' "$kit" "$KIT/manifest.json" | sha256sum --quiet -c - || die "$host: unexpected HIP kit"
    BIN=$HOME/loom/deepseek-v4.1-flash/host/zig-out/native-hip/bin
    if [[ $interactive == 1 ]]; then BIN=$HOME/loom/deepseek-v4.1-flash/service-bin; fi
    serve_env
    SERVE_ENV+=(TF_DS_POLICY="$policy")
    SERVE_ENV+=(TF_DS_INDEX_TOPK="$index_topk" TF_DS_SPARSE_INDEX="$sparse_index")
    # Four generations keep the in-place decode ring hot.
    SERVE_ENV+=(TF_COLL_SLOTS=4)
    SERVE_ENV+=(TF_DS_SCALE_WARM="$scale_warm")
    if [[ $RANK == 1 && $stable_gtt == 1 ]]; then
        SERVE_ENV+=(HSA_USERPTR_FOR_PAGED_MEM=0)
        echo 'strix1: ROCr userptr off, anonymous registered RDMA slab' >&2
    fi
    serve_cmd
    printf '%s rank %s, RDMA %s gid %s, text, context %s, pool %s, parallel %s, drafts=%s:\n' \
        "$host" "$RANK" "$RDMA_IFNAME" "$RDMA_GID" "$CONTEXT" "$POOL" "$PARALLEL" "$DRAFTS" >&2
    printf ' %q' "${SERVE_CMD[@]}" >&2; echo >&2
    build=missing
    if [[ -x $BIN/tensorfold-native && -x $BIN/tf-dsv41-lanes ]]; then
        build=$(cd "$BIN" && sha256sum tensorfold-native tf-dsv41-lanes | sha256sum | cut -d' ' -f1)
    fi
    exec 9</var/tmp/halo-gpu.lock
    flock -n 9 || die "$host: GPU lock busy"
    local avail gtt=0 f busy
    avail=$(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)
    for f in /sys/class/drm/card*/device/mem_info_gtt_total; do
        [[ -r $f ]] || continue
        gtt=$(( ( $(<"$f") - $(<"${f%total}used") ) >> 30 ))
    done
    # serve_idle checks PEAK_GIB + 8. The runtime reserve is separate.
    echo "$host: build=$build MemAvailable=${avail}GiB (need $PEAK_GIB + 8) free GTT=${gtt}GiB HIP limit=${MEMORY_LIMIT_GB}GiB reserve=${MEMORY_RESERVE_GIB}GiB" >&2
    serve_idle
    (( gtt >= PEAK_GIB )) || die "$host: insufficient GTT"
    if pgrep -x 'llama-server|loom-serve' >/dev/null; then die "$host: another model server is running"; fi
    if [[ $RANK == 0 ]]; then
        busy=$(ss -H -ltn "( sport = :$SERVE_PORT or sport = :$TP_PORT or sport = :$((TP_PORT + 16)) )")
        [[ -z $busy ]] || die "$host: HTTP or TP port busy"
    fi
    if [[ $2 == serve ]]; then
        [[ $build != missing ]] || die "$host: build and sync both fork binaries first"
        cd "$BIN"
    fi
}

# Own only the foreground run's children. Losing either rank or the SSH
# connection ends both; the lock descriptors stay held through teardown.
run_rank() {
    local peer=$1 engine status=0
    trap 'exit 130' INT TERM HUP
    trap 'kill $(jobs -pr) 2>/dev/null || :; wait' EXIT
    taskset -c "$ENGINE_CPUS" env -i "${SERVE_ENV[@]}" "${SERVE_CMD[@]}" </dev/null >&2 &
    engine=$!
    if [[ $interactive == 1 || $long == 1 ]]; then
        python3 -c '
import sys, time
low_samples = 0
while True:
    with open("/proc/meminfo") as info:
        available = next(int(line.split()[1]) for line in info if line.startswith("MemAvailable:"))
    # Ignore brief allocation spikes during client startup, not sustained pressure.
    low_samples = low_samples + 1 if available < 4 * 1024 * 1024 else 0
    if available < 3 * 1024 * 1024 or low_samples >= 10:
        sys.exit(f"DS41 stopping: memory pressure ({available // 1024} MiB available)")
    time.sleep(0.5)
' </dev/null &
        wait -n "$peer" "$engine" "$!" || status=$?
    else
        wait -n "$peer" "$engine" || status=$?
    fi
    exit "$status"
}

rank0() {
    prepare 0 serve
    if [[ $2 == --serve-compact ]]; then
        SERVE_ENV+=(TF_DS_COMPACT_GREEDY=1)
        echo 'strix2: compact GPU greedy enabled' >&2
    fi
    [[ $build == "$1" ]] || die 'fork binaries differ; sync from strix1 first'
    echo locked
    # SSH stdin stays open for this run only. EOF also stops an idle server.
    exec 8<&0
    cat <&8 >/dev/null &
    run_rank "$!"
}

pair() {
    local ssh=(ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 strix2)
    local clean='env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin bash -seuo pipefail'
    local code status=0
    code=$(declare -f prepare run_rank rank0; declare -p inline_hc stable_gtt scale_warm dspark policy interactive long streams index_topk sparse_index)
    if [[ $1 == --dry-run ]]; then
        "${ssh[@]}" "$clean" <<<"$code"$'\nprepare 0 check' || status=1
        bash -seuo pipefail <<<"$code"$'\nprepare 1 check' || status=1
        exit "$status"
    fi
    prepare 1 serve
    # Both ranks must hold the installed lock and pass preflight before either loads.
    coproc REMOTE { exec "${ssh[@]}" "${scope[*]} $clean"; }
    local peer=$REMOTE_PID locked
    printf '%s\nrank0 %s %s\n' "$code" "$build" "$1" >&"${REMOTE[1]}"
    read -r -t 60 locked <&"${REMOTE[0]}" && [[ $locked == locked ]] || die 'strix2 preflight failed'
    run_rank "$peer"
}

mode=${1:---dry-run}
if (( $# > 1 )) || [[ $mode != --dry-run && $mode != --serve && $mode != --serve-compact ]]; then
    echo 'Usage: pair.sh [--dry-run | --serve | --serve-compact]  (on strix1; Ctrl-C to stop)' >&2
    exit 2
fi
dspark=${TF_DS_DSPARK-0}
if [[ $dspark != 0 && $dspark != 1 ]]; then
    echo 'TF_DS_DSPARK must be 0 or 1' >&2
    exit 2
fi
interactive=${TF_DS_INTERACTIVE-0}
[[ $interactive == 0 || $interactive == 1 ]] || { echo 'TF_DS_INTERACTIVE must be 0 or 1' >&2; exit 2; }
streams=${TF_DS_STREAMS-1}
[[ $streams == 1 || $streams == 2 ]] || { echo 'TF_DS_STREAMS must be 1 or 2' >&2; exit 2; }
if [[ $streams == 2 && $interactive == 1 ]]; then
    echo 'The pinned interactive binaries support only one stream; use the benchmark build for two' >&2
    exit 2
fi
long=${TF_DS_LONG-0}
index_topk=${TF_DS_INDEX_TOPK-$long}
sparse_index=${TF_DS_SPARSE_INDEX-$long}
[[ $long$index_topk$sparse_index =~ ^[01]{3}$ ]] || { echo 'TF_DS_LONG, TF_DS_INDEX_TOPK and TF_DS_SPARSE_INDEX must be 0 or 1' >&2; exit 2; }
policy=${TF_DS_POLICY-off}
case "$policy" in
    off) ;;
    trace|calibrate|suffix|auto)
        [[ $dspark == 1 ]] || { echo 'TF_DS_POLICY requires TF_DS_DSPARK=1' >&2; exit 2; } ;;
    *) echo 'TF_DS_POLICY must be off, trace, calibrate, suffix or auto' >&2; exit 2 ;;
esac
if [[ $streams == 2 && $policy != off ]]; then
    echo 'Two streams use the shared DSpark scheduler; omit TF_DS_POLICY' >&2
    exit 2
fi
inline_hc=${TF_DS_HC_INLINE-0}
if [[ $inline_hc != 0 && $inline_hc != 1 ]]; then
    echo 'TF_DS_HC_INLINE must be 0 or 1' >&2
    exit 2
fi
stable_gtt=${TF_DS_STABLE_GTT-0}
if [[ $stable_gtt != 0 && $stable_gtt != 1 ]]; then
    echo 'TF_DS_STABLE_GTT must be 0 or 1' >&2
    exit 2
fi
scale_warm=${TF_DS_SCALE_WARM-0}
if [[ $scale_warm != 0 && $scale_warm != 1 ]]; then
    echo 'TF_DS_SCALE_WARM must be 0 or 1' >&2
    exit 2
fi
scope=()
if [[ $mode != --dry-run ]]; then
    scope=(systemd-run --user --scope --quiet --expand-environment=no -p MemoryMax=111G -p MemorySwapMax=0 --)
fi
local_scope=("${scope[@]}")
if [[ $interactive == 1 && -n ${INVOCATION_ID:-} ]]; then local_scope=(); fi
exec "${local_scope[@]}" env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin \
    bash -euo pipefail -c "$(declare -f prepare run_rank rank0 pair; declare -p scope inline_hc stable_gtt scale_warm dspark policy interactive long streams index_topk sparse_index); pair $mode" pair.sh
