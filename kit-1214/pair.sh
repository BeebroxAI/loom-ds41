#!/usr/bin/env bash
# Run on Strix4. Both hosts need the verified 1214 bundle and identical fork binaries.
# Default: inspect both machines. --serve: own both ranks until stopped.
# --serve-compact: exchange block winners instead of logits on unconstrained greedy decode.
# Default: DSpark, two 512K sessions with a shared 1M pool. Use draft:false to bypass.
# TF_DS_STREAMS=3 or 4 shares the same total pool, not 512K per client.
# TF_DS_DSPARK=0 ./pair.sh --serve  # native-only
# TF_DS_INTERACTIVE=0 ./pair.sh --serve  # loopback benchmark endpoint on port 18143
# With DSpark, TF_DS_POLICY=trace|calibrate|suffix|auto (default off).
# For sampled requests set draft_temperature to a multiplier of temperature.
# TF_DS_HC_INLINE=0 ./pair.sh --serve  # disable the two-launch residual mix
# TF_DS_STABLE_GTT=1 ./pair.sh --serve  # avoid movable ROCr allocations on the worker
# TF_DS_SCALE_WARM=0 ./pair.sh --serve  # omit rank-local Engram scale read-ahead
# TF_DS_FILL_SLICE_ROWS=0 ./pair.sh --serve  # disable subdivision during concurrent decode
# TF_DS_ROCE_VLAN=loom3913 TF_RDMA_SL=3 selects a preconfigured tagged test path.
# TF_DS_ENGRAM_LOOKAHEAD=1 overlaps the worker's protected buffered prompt reads.
# TF_DS_XDNA_SOCKET=/absolute/path enables the head's optional DSpark scorer.
set -euo pipefail

prepare() {
    local host=strix3 deploy=$HOME/tfp-1214/deploy/0145d7f1e594 root=$HOME/loom/deepseek-v4.1-flash-1214-18091
    [[ $1 == 0 ]] && host=strix4
    [[ $(hostname -s) == "$host" ]] || { echo "rank $1 requires $host" >&2; exit 1; }
    TF_SERVE_CONF=$root/serve-1214.conf
    source "$root/host/tools/dsv41-hip/serve_lib.sh"
    local config=db0d20ae7c5c27fca948e3400e5b35bb722e99bae66560f96172f380dcd9d24f
    printf '%s  %s\n' "$config" "$TF_SERVE_CONF" | sha256sum --quiet -c - || die "$host: unexpected serve.conf"
    serve_load "$1"
    [[ $DEPLOY_DIR == "$deploy" && $COLL_KIND == rdma && $MASTER_IP == 10.10.10.104 ]] || die "$host: wrong deployment or transport"
    if [[ -n $roce_vlan ]]; then
        local port=/sys/class/infiniband/rocep101s0/ports/1 f idx
        RDMA_GID=
        for f in "$port"/gid_attrs/ndevs/*; do
            [[ $(cat "$f" 2>/dev/null) == "$roce_vlan" ]] || continue
            idx=${f##*/}
            [[ $(<"$port/gid_attrs/types/$idx") == 'RoCE v2' && $(<"$port/gids/$idx") == 0000:0000:0000:0000:0000:ffff:* ]] || continue
            [[ -z $RDMA_GID ]] || die "$host: multiple IPv4 GIDs for $roce_vlan"
            RDMA_GID=$idx
        done
        [[ -n $RDMA_GID ]] || die "$host: missing RoCE v2 IPv4 GID for $roce_vlan"
    fi
    [[ $BUNDLE_SHA256 =~ ^[0-9a-f]{64}$ ]] || die "$host: missing 1214 bundle pin"
    [[ $(systemctl show -p ActiveState --value halogen-gpu-watchdog.timer) == inactive ]] || die "$host: legacy GPU watchdog active"
    BIN=$root/host/zig-out/native-hip/bin
    CONTEXT=8192 STREAMS=$streams PARALLEL=$streams
    DRAFTS=$dspark
    # Overlap immutable weight reads with the previous layer's gathers.
    # serve_env also enables HIP's concurrent graph segment scheduler.
    L2_PREFETCH=1
    # Inline mode pairs the residual update with the mix, then Sinkhorn
    # with collapse/RMSNorm. Both ranks must advertise the same plan.
    HC_INLINE=$inline_hc
    if [[ $interactive == 0 ]]; then
        SERVE_HOST=127.0.0.1 SERVE_PORT=18143 MAX_TOKENS=256 TOP_K_MAX=0
    fi
    if [[ $long == 1 ]]; then
        CONTEXT=524288
    fi
    POOL=$((CONTEXT * STREAMS))
    if (( POOL > 1048576 )); then POOL=1048576; fi
    # Four generations; each slot also accommodates the 25 MiB Engram transfer.
    if [[ $RANK == 0 && $MODALITIES == text_image ]]; then
        printf '%s  %s\n' "$VISION_MANIFEST_SHA256" "$VISION_DIR/SHA256SUMS" | sha256sum --quiet -c - || die "$host: unexpected 1214 vision manifest"
    fi
    serve_check  # verified rank cache, bundle manifest, both kits, RoCE device/GID and memlock
    local kit=43c0b892b3395ef42eb71b90edceedb289e2a530acb69a4eca4b7ddf51d33f5b
    printf '%s  %s\n' "$kit" "$KIT/manifest.json" | sha256sum --quiet -c - || die "$host: unexpected HIP kit"
    local rocm=$HOME/opt/rocm-10.0
    [[ -r $rocm/lib/libamdhip64.so.7 ]] || die "$host: missing ROCm runtime"
    serve_env
    SERVE_ENV+=(ROCM_PATH="$rocm" LD_LIBRARY_PATH="$rocm/lib:$rocm/lib/llvm/lib")
    if [[ $tinyerc1 == 1 ]]; then
        SERVE_ENV+=(TF_DS_TINYERC1="$root/adapters/tiny-erc1")
    fi
    if [[ $loop_max == 1 ]]; then
        SERVE_ENV+=(TF_DS_LOOP_MAX="$root/adapters/loop-1214")
    fi
    SERVE_ENV+=(TF_DS_POLICY="$policy")
    SERVE_ENV+=(TF_DS_INDEX_TOPK="$index_topk" TF_DS_SPARSE_INDEX="$sparse_index")
    SERVE_ENV+=(TF_COLL_SLOTS=4 TF_RDMA_SL="$roce_sl")
    SERVE_ENV+=(TF_DS_SCALE_WARM="$scale_warm")
    SERVE_ENV+=(TF_DS_PROMPT_READS="$prompt_reads")
    SERVE_ENV+=(TF_DS_PROMPT_QD="${prompt_qd[$RANK]}")
    if [[ $engram_trace == 1 ]]; then SERVE_ENV+=(TF_DS_ENGRAM_TRACE_RANK="$RANK"); fi
    if [[ $RANK == 1 ]]; then
        SERVE_ENV+=(TF_DS_WEIGHT_CACHE=buffered TF_DS_ENGRAM_LOOKAHEAD="$lookahead")
    fi
    if [[ $RANK == 0 ]]; then
        SERVE_ENV+=(TF_DS_FILL_SLICE_ROWS="$slice_rows")
        # A single DSpark chain shares more experts at widths 4 and 5.
        # Concurrent windows still use the deployment's ROUND_MS profile.
        if [[ $dspark == 1 ]]; then
            if [[ -n $xdna_socket ]]; then
                SERVE_ENV+=(TF_DS_XDNA_SOCKET="$xdna_socket" TF_DS_XDNA_WAIT_US="$xdna_wait")
            fi
            SERVE_ENV+=(TF_DS_SOLO_MS=32.7,39.7,45.7,47.8,51.8,55.8)
        fi
    fi
    if [[ $RANK == 1 && $stable_gtt == 1 ]]; then
        SERVE_ENV+=(HSA_USERPTR_FOR_PAGED_MEM=0)
        echo 'strix3: ROCr userptr off, anonymous registered RDMA slab' >&2
    fi
    serve_cmd
    printf '%s rank %s, RDMA %s gid %s, %s, context %s, pool %s, parallel %s, drafts=%s:\n' \
        "$host" "$RANK" "$RDMA_IFNAME" "$RDMA_GID" "$MODALITIES" "$CONTEXT" "$POOL" "$PARALLEL" "$DRAFTS" >&2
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
    # systemd stops the pair with TERM. Keep the EXIT cleanup on every path.
    trap 'exit 0' TERM
    trap 'exit 130' INT HUP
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

rank1() {
    prepare 1 serve
    [[ $build == "$1" ]] || die 'fork binaries differ; sync from strix3 first'
    echo locked
    # SSH stdin stays open for this run only. EOF also stops an idle server.
    exec 8<&0
    cat <&8 >/dev/null &
    run_rank "$!"
}

pair() {
    local ssh=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 strix3)
    local clean='env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin bash -seuo pipefail'
    local code status=0
    code=$(declare -f prepare run_rank rank1; declare -p inline_hc stable_gtt scale_warm prompt_reads prompt_qd engram_trace lookahead roce_vlan roce_sl slice_rows dspark policy interactive long streams index_topk sparse_index tinyerc1 loop_max)
    if [[ $1 == --dry-run ]]; then
        "${ssh[@]}" "$clean" <<<"$code"$'\nprepare 1 check' || status=1
        code+=$'\n'$(declare -p xdna_socket xdna_wait)
        bash -seuo pipefail <<<"$code"$'\nprepare 0 check' || status=1
        exit "$status"
    fi
    prepare 0 serve
    if [[ $1 == --serve-compact ]]; then
        SERVE_ENV+=(TF_DS_COMPACT_GREEDY=1)
    fi
    # Both ranks must hold the installed lock and pass preflight before either loads.
    coproc REMOTE { exec "${ssh[@]}" "${scope[*]} $clean"; }
    local peer=$REMOTE_PID locked
    printf '%s\nrank1 %s\n' "$code" "$build" >&"${REMOTE[1]}"
    read -r -t 60 locked <&"${REMOTE[0]}" && [[ $locked == locked ]] || die 'strix3 preflight failed'
    run_rank "$peer"
}

mode=${1:---dry-run}
if (( $# > 1 )) || [[ $mode != --dry-run && $mode != --serve && $mode != --serve-compact ]]; then
    echo 'Usage: pair.sh [--dry-run | --serve | --serve-compact]  (on strix4; Ctrl-C to stop)' >&2
    exit 2
fi
[[ $(hostname -s) == strix4 ]] || { echo 'Run pair.sh on strix4' >&2; exit 1; }
dspark=${TF_DS_DSPARK-1}
tinyerc1=${TF_DS_ENABLE_TINYERC1-0}
[[ $tinyerc1 == 0 || $tinyerc1 == 1 ]] || { echo 'TF_DS_ENABLE_TINYERC1 must be 0 or 1' >&2; exit 2; }
loop_max=${TF_DS_ENABLE_LOOP_MAX-0}
[[ $loop_max == 0 || $loop_max == 1 ]] || { echo 'TF_DS_ENABLE_LOOP_MAX must be 0 or 1' >&2; exit 2; }
if [[ $dspark != 0 && $dspark != 1 ]]; then
    echo 'TF_DS_DSPARK must be 0 or 1' >&2
    exit 2
fi
interactive=${TF_DS_INTERACTIVE-1}
[[ $interactive == 0 || $interactive == 1 ]] || { echo 'TF_DS_INTERACTIVE must be 0 or 1' >&2; exit 2; }
streams=${TF_DS_STREAMS-2}
[[ $streams =~ ^[1-4]$ ]] || { echo 'TF_DS_STREAMS must be 1 through 4' >&2; exit 2; }
long=${TF_DS_LONG-1}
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
if [[ $streams != 1 && $policy != off ]]; then
    echo 'Multiple streams use the shared DSpark scheduler; omit TF_DS_POLICY' >&2
    exit 2
fi
slice_rows=${TF_DS_FILL_SLICE_ROWS-1024}
case "$slice_rows" in
    0|512|1024) ;;
    *) echo 'TF_DS_FILL_SLICE_ROWS must be 0, 512 or 1024' >&2; exit 2 ;;
esac
inline_hc=${TF_DS_HC_INLINE-1}
if [[ $inline_hc != 0 && $inline_hc != 1 ]]; then
    echo 'TF_DS_HC_INLINE must be 0 or 1' >&2
    exit 2
fi
stable_gtt=${TF_DS_STABLE_GTT-0}
if [[ $stable_gtt != 0 && $stable_gtt != 1 ]]; then
    echo 'TF_DS_STABLE_GTT must be 0 or 1' >&2
    exit 2
fi
scale_warm=${TF_DS_SCALE_WARM-1}
if [[ $scale_warm != 0 && $scale_warm != 1 ]]; then
    echo 'TF_DS_SCALE_WARM must be 0 or 1' >&2
    exit 2
fi
prompt_reads=${TF_DS_PROMPT_READS-protected}
case "$prompt_reads" in
    baseline|unique|protected) ;;
    *) echo 'TF_DS_PROMPT_READS must be baseline, unique or protected' >&2; exit 2 ;;
esac
# Rank 0 (head), rank 1 (worker). Zero preserves the buffered reader pool.
prompt_qd=("${TF_DS_PROMPT_QD-0}" "${TF_DS_PROMPT_QD_WORKER-${TF_DS_PROMPT_QD-0}}")
for qd in "${prompt_qd[@]}"; do
    case "$qd" in
        0|16|32|64|128) ;;
        *) echo 'Prompt queue depth must be 0, 16, 32, 64 or 128' >&2; exit 2 ;;
    esac
done
engram_trace=${TF_DS_ENGRAM_TRACE-0}
if [[ $engram_trace != 0 && $engram_trace != 1 ]]; then
    echo 'TF_DS_ENGRAM_TRACE must be 0 or 1' >&2
    exit 2
fi
roce_sl=${TF_RDMA_SL-0}
roce_vlan=${TF_DS_ROCE_VLAN-}
[[ $roce_sl =~ ^[0-7]$ && $roce_vlan =~ ^[a-zA-Z0-9_.-]{0,15}$ ]] || { echo 'Invalid RoCE service level or VLAN interface' >&2; exit 2; }
[[ $roce_sl == 0 || -n $roce_vlan ]] || { echo 'Nonzero service level requires TF_DS_ROCE_VLAN' >&2; exit 2; }
lookahead=${TF_DS_ENGRAM_LOOKAHEAD-0}
[[ $lookahead == 0 || ( $lookahead == 1 && $prompt_reads == protected && ${prompt_qd[1]} == 0 ) ]] || { echo 'Engram lookahead requires protected buffered worker reads' >&2; exit 2; }
xdna_socket=${TF_DS_XDNA_SOCKET-}
xdna_wait=${TF_DS_XDNA_WAIT_US-350}
[[ -z $xdna_socket || ( $xdna_socket == /* && ${#xdna_socket} -lt 108 && $dspark == 1 ) ]] || { echo 'XDNA requires DSpark and an absolute Unix socket path' >&2; exit 2; }
[[ $xdna_wait =~ ^(0|[1-9][0-9]{0,3})$ && $xdna_wait -le 2000 ]] || { echo 'XDNA wait must be 0..2000 us' >&2; exit 2; }
scope=()
if [[ $mode != --dry-run ]]; then
    scope=(systemd-run --user --scope --quiet --expand-environment=no -p MemoryMax=111G -p MemorySwapMax=0 --)
fi
local_scope=("${scope[@]}")
if [[ $interactive == 1 && -n ${INVOCATION_ID:-} ]]; then local_scope=(); fi
exec "${local_scope[@]}" env -i HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin \
    bash -euo pipefail -c "$(declare -f prepare run_rank rank1 pair; declare -p scope inline_hc stable_gtt scale_warm prompt_reads prompt_qd engram_trace lookahead roce_vlan roce_sl xdna_socket xdna_wait slice_rows dspark policy interactive long streams index_topk sparse_index tinyerc1 loop_max); pair $mode" pair.sh
