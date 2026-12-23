#!/usr/bin/env bash
# M1 candidate loopback lifecycle on strix4. Never modifies production binaries or unit files.
# Usage: cand-m1-run.sh start | stop | restore-prod | status
set -euo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
D=$HOME/loom/sched-20261220/m1
BDIR=$HOME/loom/sched-20261220/bin-abl
PROD_ROOT=$HOME/loom/deepseek-v4.1-flash-1214-18091
UNIT=dsv41-1214-loom-ab.service
CAND=dsv41-cand-abl.service
PROF=$XDG_RUNTIME_DIR/$UNIT.profiles
BASE_URL=http://127.0.0.1:18143
PROD_URL=http://192.168.88.240:18091

say() { echo "$(date -u +%H:%M:%S) $*"; }

gone() {
    local k
    for k in $(seq 45); do
        if ! pgrep -x 'tensorfold-nati|tf-dsv41-lanes' >/dev/null && ! ssh -o BatchMode=yes -o ConnectTimeout=5 strix3 "pgrep -x 'tensorfold-nati|tf-dsv41-lanes'" >/dev/null; then
            return 0
        fi
        sleep 2
    done
    return 1
}

smu_ok() {
    local n
    n=$(journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l) || n=0
    [[ $n -eq 0 ]] || { say "ALERT: SMU No response on strix4 ($n lines)"; return 1; }
    ssh -o BatchMode=yes strix3 "journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l" | awk '$1 != 0 { exit 1 }'
}

ready_cand() {
    local k
    for k in $(seq 120); do
        if curl -fs --max-time 2 "$BASE_URL/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then
            if curl -fs --max-time 2 "$BASE_URL/v1/models" 2>/dev/null | grep -q 'dsv41-1214-loom-ab-wide-t1'; then
                return 0
            fi
        fi
        systemctl --user is-active --quiet "$CAND" || { say "candidate unit exited before ready"; return 1; }
        smu_ok || return 1
        sleep 2
    done
    return 1
}

ready_prod() {
    local k
    for k in $(seq 150); do
        if curl -fs --max-time 2 "$PROD_URL/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then
            return 0
        fi
        systemctl --user is-active --quiet "$UNIT" || return 1
        sleep 2
    done
    return 1
}

case ${1:-} in
start)
    smu_ok
    # Save .profiles if present before stopping prod (unit ExecStopPost removes it on clean success stops)
    if [[ -e $PROF ]]; then cp -p "$PROF" "$D/profiles.saved"; fi
    systemctl --user stop "$CAND" 2>/dev/null || true
    if systemctl --user is-active --quiet "$UNIT"; then
        systemctl --user stop "$UNIT"
        say "stopped production unit rc=$?"
    fi
    gone || { say "engine processes did not exit"; exit 1; }
    cd "$D"
    # Preflight (SMU guard, kit/bundle/config pins, binary presence on both ranks) on candidate pair-m1.sh
    TF_DS_ENABLE_TINYERC1=1 TF_DS_ENABLE_LOOP_MAX=1 TF_DS_INTERACTIVE=0 TF_DS_BIN_DIR="loom/sched-20261220/bin-abl" \
        TF_DS_L2_DIR="loom/deepseek-v4.1-flash-1214-18091/adapters/tiny-erc3" bash "$D/pair-m1.sh" --dry-run
    say "candidate preflight dry-run passed; starting candidate on 127.0.0.1:18143"
    systemctl --user reset-failed "$CAND" 2>/dev/null || true
    systemd-run --user --quiet --unit=dsv41-cand-abl --collect \
        -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0 \
        --working-directory="$PROD_ROOT" \
        --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4 \
        --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1 \
        --setenv=TF_DS_L2_DIR="loom/deepseek-v4.1-flash-1214-18091/adapters/tiny-erc3" \
        --setenv=TF_DS_BIN_DIR="loom/sched-20261220/bin-abl" \
        --setenv=TF_DS_MAX_TOKENS_CAP=8192 \
        "$D/pair-m1.sh" --serve-compact
    if ready_cand; then
        say "candidate READY on $BASE_URL"
        curl -fs "$BASE_URL/v1/models" | jq -c '[.data[].id]'
        (cd "$BDIR" && sha256sum tensorfold-native tf-dsv41-lanes)
    else
        say "candidate FAILED readiness"
        journalctl --user -u "$CAND" --no-pager -o cat | tail -40 | cut -c1-300
        exit 1
    fi
    ;;
stop)
    systemctl --user stop "$CAND" 2>/dev/null || true
    gone || { say "candidate engine processes still alive after stop"; exit 1; }
    say "candidate stopped and both ranks gone"
    ;;
restore-prod)
    systemctl --user stop "$CAND" 2>/dev/null || true
    gone || { say "engine processes still present; refusing to start production"; exit 1; }
    if [[ -e $D/profiles.saved ]]; then cp -p "$D/profiles.saved" "$PROF"; fi
    smu_ok || { say "SMU fault detected; NOT auto-starting production without operator awareness"; }
    systemctl --user start "$UNIT"
    say "production start issued"
    ready_prod || { say "production failed readiness within timeout"; exit 1; }
    curl -fs "$PROD_URL/health" | jq -c '{status, model, warming, models: [.model_ids[]?]}'
    (cd "$PROD_ROOT/host/zig-out/native-hip/bin" && sha256sum tensorfold-native tf-dsv41-lanes)
    ;;
status)
    systemctl --user is-active "$UNIT" "$CAND" || true
    curl -fs --max-time 3 "$PROD_URL/health" | jq -c '{status,warming}' 2>/dev/null || echo "prod :18091 not serving"
    curl -fs --max-time 3 "$BASE_URL/health" | jq -c '{status,warming}' 2>/dev/null || echo "cand :18143 not serving"
    ;;
*)
    echo "Usage: $0 start|stop|restore-prod|status" >&2; exit 2 ;;
esac
