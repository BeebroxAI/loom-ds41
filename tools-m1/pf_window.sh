#!/usr/bin/env bash
# Controlled loopback 64K cold-prefill window. Runs on strix4. Always restores production on exit.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
D=$HOME/loom/sched-20261220/m1
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles
BASE=http://127.0.0.1:18143
OUT=$D/pfwin-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_pfwin_dir"
ARMUNIT=dsv41-pf-arm

log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/window.log"; }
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
    local url=$1
    for _ in $(seq 150); do
        if curl -fs --max-time 2 "$url/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    return 1
}

restore_prod() {
    local rc=$?
    trap - EXIT INT TERM
    log "EXIT trap: stopping loopback candidate units and restoring production..."
    systemctl --user stop "${ARMUNIT}.service" dsv41-pf-mon.service >/dev/null 2>&1 || true
    gone || log "WARN: processes lingered after stop"
    [[ -e $D/profiles.pre-pfwin ]] && cp -p "$D/profiles.pre-pfwin" "$PROF"
    systemctl --user start "$UNIT" >/dev/null 2>&1 || true
    if ready_url http://192.168.88.240:18091; then
        log "Production restored and READY on :18091"
        (cd "$R/host/zig-out/native-hip/bin" && sha256sum tensorfold-native tf-dsv41-lanes) > "$OUT/restored_prod_hashes.txt"
    else
        log "ERROR: production failed to become ready!"
    fi
    touch "$OUT/WINDOW_DONE"
    log "Window finished (rc=$rc). Output dir: $OUT"
    exit $rc
}
trap restore_prod EXIT INT TERM

smu_clean || { log "SMU not clean at start — aborting without touching production"; exit 3; }
[[ -e $PROF ]] && cp -p "$PROF" "$D/profiles.pre-pfwin"
systemctl --user is-active "$UNIT" > "$OUT/prod_was_active.txt" || true

# Generate prompts BEFORE stopping production (CPU only, nice -15)
if [[ ! -s $D/pf_prompts.json ]]; then
    log "Generating disjoint 64K BPE prompts on CPU (nice)..."
    nice -n 15 python3 "$D/make_pf_prompts.py" "$R/model/tokenizer.json" "$D/corpus.txt" "$D/pf_prompts.json" 8 >> "$OUT/window.log" 2>&1 || {
        log "Prompt generation failed — restoring prod"; exit 4; }
fi
log "Prompts ready. Stopping production for controlled loopback window."
systemctl --user stop "$UNIT"
gone || { log "Production processes did not exit cleanly"; exit 2; }

run_arm() {
    local name=$1 order=$2; shift 2
    local t_start
    t_start=$(date '+%Y-%m-%d %H:%M:%S')
    log "=== ARM $name starting (env: $*) ==="
    local args=(
        --unit="$ARMUNIT" --quiet --collect
        -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0
        --working-directory="$R"
        --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4
        --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1
        --setenv=TF_DS_MAX_TOKENS_CAP=8192
    )
    local kv
    for kv in "$@"; do args+=("--setenv=$kv"); done
    args+=("$D/pair-pf.sh" --serve-compact)
    local t0
    t0=$(date +%s)
    if ! systemd-run --user "${args[@]}"; then
        log "ARM $name systemd-run failed"
        return 1
    fi
    # lightweight host telemetry sampler while arm runs (pure sysfs/proc reads, 1s cadence)
    python3 - "$OUT/${name}_sys.csv" <<'EOF' &
import time, sys
out = open(sys.argv[1], 'w')
t_end = time.time() + 420
while time.time() < t_end:
    pw = ''
    try:
        import glob
        for h in glob.glob('/sys/class/drm/card*/device/hwmon/hwmon*/power1_average'):
            pw = open(h).read().strip()
            break
    except Exception:
        pass
    gb = ''
    try:
        import glob
        for f in glob.glob('/sys/class/drm/card*/device/gpu_busy_percent'):
            gb = open(f).read().strip()
            break
    except Exception:
        pass
    out.write(f"{time.time():.1f},{pw},{gb}\n")
    out.flush()
    time.sleep(1)
EOF
    local mon_pid=$!
    if ready_url "$BASE"; then
        local tr=$(( $(date +%s) - t0 ))
        log "ARM $name READY in ${tr}s on loopback"
        python3 -u "$D/cold_pf_run.py" --url "$BASE" --prompts "$D/pf_prompts.json" \
            --order "$order" --out "$OUT/${name}.json" > "$OUT/${name}.log" 2>&1
        cat "$OUT/${name}.log" | tee -a "$OUT/window.log"
    else
        log "ARM $name FAILED readiness"
        journalctl --user --no-pager -o cat --since "$t_start" | tail -40 | tee -a "$OUT/window.log"
    fi
    kill "$mon_pid" 2>/dev/null || true
    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    gone || log "WARN arm $name processes lingered"
    journalctl --user --no-pager -o cat --since "$t_start" | grep -E '"zip_clocks"|"tl": "slice"|prompt cache:|done ' > "$OUT/${name}_journal.txt" || true
    sleep 5
}

# Latin square order of timed prompts (indices 1..4; warmup uses 0; spares 5..7 for retries)
run_arm A_base        1,2,3,4
run_arm B_slice2048   2,3,4,1 TF_DS_FILL_SLICE_ROWS=0
run_arm C_qd64_cache  3,4,1,2 TF_DS_FILL_SLICE_ROWS=0 TF_DS_PROMPT_QD=64 TF_DS_WEIGHT_CACHE_BOTH=1
# Arm D: compare C vs A; also test io_uring QD=64 + buffered cache + prompt AIO? Keep D = slice0 + QD=32 + weight cache + AIO=1 variant separate? Use D for unique-only mode + QD=128
run_arm D_qd128_aio1  4,1,2,3 TF_DS_FILL_SLICE_ROWS=0 TF_DS_PROMPT_QD=128 TF_DS_PROMPT_READS=unique

log "All arms complete; exiting to restore production."
exit 0
