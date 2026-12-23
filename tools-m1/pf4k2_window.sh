#!/usr/bin/env bash
# Chained after window 2: tests mapped-buffer chunk_rows=4096 (bin-pf4k2) vs production 2048 baseline.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
D=$HOME/loom/sched-20261220/m1
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles
BASE=http://127.0.0.1:18143
OUT=$D/pf4k2win-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_pf4k2win_dir"
ARMUNIT=dsv41-pf4k2-arm

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/window.log"; }

# Wait for previous window unit (incl. its production restore) to finish
for _ in $(seq 720); do
    if ! systemctl --user is-active --quiet dsv41-pf4k-win.service; then break; fi
    sleep 5
done
if systemctl --user is-active --quiet dsv41-pf4k-win.service; then
    log "Previous window still active after 1h — aborting without touching prod"
    exit 3
fi
log "Previous window done. Checking production healthy and SMU clean before this window."

smu_clean() {
    local n4 n3
    n4=$(journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l) || n4=0
    n3=$(ssh -T -o BatchMode=yes strix3 "journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l" 2>/dev/null || echo 99)
    log "SMU No response: strix4=$n4 strix3=$n3"
    [[ $n4 -eq 0 && $n3 -eq 0 ]]
}
gone() {
    for _ in $(seq 30); do
        if ! pgrep -x 'tensorfold-nati' >/dev/null && ! pgrep -x 'tf-dsv41-lanes' >/dev/null && \
           ssh -T -o BatchMode=yes strix3 '! pgrep -x "tensorfold-nati" >/dev/null && ! pgrep -x "tf-dsv41-lanes" >/dev/null'; then
            return 0
        fi
        sleep 2
    done
    return 1
}
ready_url() {
    local url=$1 check_unit=${2-}
    for _ in $(seq 150); do
        if curl -fs --max-time 2 "$url/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        if [[ -n $check_unit ]] && ! systemctl --user is-active --quiet "$check_unit"; then
            # unit may still be activating between start transitions; only fail if it actually failed or exited inactive after attempt
            if systemctl --user is-failed --quiet "$check_unit"; then return 1; fi
        fi
        sleep 2
    done
    return 1
}
PROD_STOPPED=0
smu_clean || { log "SMU not clean — aborting"; exit 3; }
ready_url http://192.168.88.240:18091 || { log "Production not healthy before window — aborting"; exit 3; }

[[ -e $PROF ]] && cp -p "$PROF" "$D/profiles.pre-pf4k2"
restore_prod() {
    local rc=$?
    trap - EXIT INT TERM
    log "EXIT trap (PROD_STOPPED=$PROD_STOPPED): cleaning up and restoring if needed..."
    systemctl --user stop "${ARMUNIT}.service" >/dev/null 2>&1 || true
    if [[ $PROD_STOPPED == 0 ]]; then
        touch "$OUT/WINDOW_DONE"
        log "Production was never stopped by this script; leaving it untouched."
        exit $rc
    fi
    gone || log "WARN: processes lingered after stop"
    [[ -e $D/profiles.pre-pf4k2 ]] && cp -p "$D/profiles.pre-pf4k2" "$PROF"
    systemctl --user start "$UNIT" >/dev/null 2>&1 || true
    if ready_url http://192.168.88.240:18091; then
        log "Production restored and READY on :18091"
        (cd "$R/host/zig-out/native-hip/bin" && sha256sum tensorfold-native tf-dsv41-lanes) > "$OUT/restored_prod_hashes.txt"
    else
        log "ERROR: production failed to become ready!"
    fi
    touch "$OUT/WINDOW_DONE"
    log "Window finished (rc=$rc). Dir: $OUT"
    exit $rc
}
trap restore_prod EXIT INT TERM

log "Running offline variable-binding preflight of pair-pf2.sh..."
sed '/^exec /,$d' "$D/pair-pf2.sh" > "$OUT/.vars.sh"
if ! bash -c 'set -euo pipefail; source "$1" --serve-compact; declare -p pf_slot_kib weight_cache_both engram_aio_val zip_clocks timeline_flag wide_t1 loop_max >/dev/null' _ "$OUT/.vars.sh"; then
    log "Variable-binding preflight FAILED — aborting without stopping production"
    exit 9
fi
PROD_STOPPED=1
systemctl --user stop "$UNIT"
gone || { log "Production processes did not exit cleanly"; exit 2; }

run_arm() {
    local name=$1 bindir=$2 pf_nm=$3 slot_kib=$4 order=$5
    local t_start
    t_start=$(date '+%Y-%m-%d %H:%M:%S')
    log "=== ARM $name starting (bin_dir=$bindir TF_DS_PF_NM=$pf_nm SLOT_KIB=$slot_kib order=$order) ==="
    local envs=(
        --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4
        --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1
        --setenv=TF_DS_MAX_TOKENS_CAP=8192
        --setenv=TF_DS_ZIP_CLOCKS=1 --setenv=TF_DS_TIMELINE=1
    )
    if [[ -n $bindir ]]; then envs+=(--setenv=TF_DS_BIN_DIR="$bindir"); fi
    if [[ -n $pf_nm ]]; then envs+=(--setenv=TF_DS_PF_NM="$pf_nm"); fi
    if [[ -n $slot_kib ]]; then envs+=(--setenv=TF_DS_PF_SLOT_KIB="$slot_kib"); fi
    local t0
    t0=$(date +%s)
    if ! systemd-run --user --unit="$ARMUNIT" --quiet --collect \
        -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0 -p LimitMEMLOCK=infinity \
        --working-directory="$R" "${envs[@]}" \
        "$D/pair-pf2.sh" --serve-compact; then
        log "ARM $name systemd-run failed"
        return 1
    fi
    if ready_url "$BASE" "${ARMUNIT}.service"; then
        log "ARM $name READY in $(( $(date +%s) - t0 ))s on loopback"
        python3 -u "$D/cold_pf_run.py" --url "$BASE" --prompts "$D/pf_prompts3.json" \
            --order "$order" --out "$OUT/${name}.json" > "$OUT/${name}.log" 2>&1
        cat "$OUT/${name}.log" | tee -a "$OUT/window.log"
        python3 - "$BASE" "$D/pf_prompts3.json" > "$OUT/${name}_draft_parity.log" 2>&1 <<'EOF'
import json, sys, urllib.request
url, pf = sys.argv[1], sys.argv[2]
P = json.load(open(pf))['prompts']
def gen(ids, draft):
    body = {'model': 'dsv41-1214-loom-ab', 'prompt': ids, 'max_tokens': 64, 'temperature': 0, 'draft': draft, 'stream': False}
    req = urllib.request.Request(url + '/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as r:
        o = json.load(r)
    return o['choices'][0]['text']
ok = 0
for idx in (5, 6):
    ids = P[idx][:16384]
    same = gen(ids, True) == gen(ids, False)
    ok += int(same)
    print(f'prompt idx={idx} 16K draft_vs_native_match={same}', flush=True)
print(f'DRAFT_PARITY {ok}/2')
assert ok == 2
EOF
        echo "draft parity -> $(tail -1 "$OUT/${name}_draft_parity.log")" | tee -a "$OUT/window.log"
    else
        log "ARM $name FAILED readiness"
        journalctl --user -u "${ARMUNIT}.service" --no-pager -o cat --since "$t_start" | grep -v -E "Disconnected|disconnect|watchdog|rdma_delta" | tail -30 | tee -a "$OUT/window.log"
    fi
    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    gone || log "WARN arm $name processes lingered"
    journalctl --user --no-pager -o cat --since "$t_start" | grep -E '"zip_clocks"|"tl": "slice"|prompt cache:|done |collectives \(stream' > "$OUT/${name}_journal.txt" || true
    grep 'collectives (stream' "$OUT/${name}_journal.txt" | tail -2 | tee -a "$OUT/window.log"
    sleep 5
}

# Fresh prompts generated on CPU before stopping production is handled outside; here just check file exists.
run_arm R1_prod2048 "" "" "" 1,2,3,4
run_arm R2_4096_map_nm64 "loom/sched-20261220/bin-pf4k2" "64" "45056" 2,3,4,1
run_arm R3_4096_map_nm128 "loom/sched-20261220/bin-pf4k2" "128" "45056" 3,4,1,2

log "All arms complete; exiting to restore production."
exit 0
