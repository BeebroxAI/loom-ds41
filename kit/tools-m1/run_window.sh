#!/usr/bin/env bash
# M1 maintenance window runner: runs ON strix4 under a transient user unit so it survives SSH drops.
# Trap guarantees production :18091 is restored on exit/error/interrupt.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
D=$HOME/loom/sched-20261220/m1
OUT=$D/window-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_window_dir"
BASE=http://127.0.0.1:18143
MODELS_CAND="dsv41-1214-loom-ab,dsv41-1214-loom-ab-efficient,dsv41-1214-loom-ab-wide-t1,dsv41-1214-loom-ab-max"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

smu_clean() {
    local n4 n3
    n4=$(journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l) || n4=0
    n3=$(ssh -o BatchMode=yes strix3 "journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l" 2>/dev/null || echo 1)
    log "SMU No response counts: strix4=$n4 strix3=$n3"
    [[ $n4 -eq 0 && $n3 -eq 0 ]]
}

restore() {
    log "Restoring production :18091 ..."
    bash "$D/cand-m1-run.sh" restore-prod > "$OUT/restore_prod.log" 2>&1
    rc=$?
    cat "$OUT/restore_prod.log"
    log "restore-prod rc=$rc"
}
trap restore EXIT INT TERM

T_START=$(date +%s)
log "M1 window started; output dir $OUT"
smu_clean || { log "Pre-existing SMU fault — aborting before stopping production"; exit 3; }

log "Starting candidate loopback pair (stops production) ..."
if ! bash "$D/cand-m1-run.sh" start > "$OUT/cand_start.log" 2>&1; then
    cat "$OUT/cand_start.log"
    log "Candidate start failed; restoring production now."
    exit 2
fi
cat "$OUT/cand_start.log"
T_READY=$(date +%s)
log "Candidate ready after $((T_READY - T_START)) s. Production is down; running gates and measurements."

journalctl --user -u dsv41-cand-abl.service --since "@$((T_START - 5))" --no-pager -o cat > "$OUT/cand_journal_start.log" 2>&1 || true

log "Running M1 functional gates (§7) ..."
python3 -u "$D/m1_gates.py" --url "$BASE" --pre-l1 "$D/pre_upgrade_L1_token_hashes.json" \
    --l1-script "$D/l1_parity_probes.py" --out "$OUT/gates_result.json" > "$OUT/gates.log" 2>&1
GATES_RC=$?
cat "$OUT/gates.log"
log "m1_gates.py rc=$GATES_RC"

if smu_clean; then
    log "Running candidate speed snapshot (L1, L2-TinyERC3, L3-wide-t1, L4) ..."
    python3 -u "$D/speed_snapshot.py" --url "$BASE" --models "$MODELS_CAND" --reps 3 \
        --out "$OUT/cand_speed.json" > "$OUT/cand_speed.log" 2>&1
    SPEED_RC=$?
    cat "$OUT/cand_speed.log"
    log "speed_snapshot.py rc=$SPEED_RC"

    if smu_clean; then
        log "Running short econ_eval smoke (4 tasks x 4 arms, thinking on, max_tokens=768, per-task pair joules) ..."
        # economics_power.py sits beside econ_eval.py in $D
        PYTHONPATH="$D:$HOME/loom/deepseek-v4.1-flash-1214-18091" python3 -u "$D/econ_eval.py" \
            --url "$BASE" \
            --models dsv41-1214-loom-ab,dsv41-1214-loom-ab-efficient,dsv41-1214-loom-ab-wide-t1,dsv41-1214-loom-ab-max \
            --panel "$D/panel_smoke.json" --limit 4 --quartets 4 --thinking on --reasoning-effort 75 \
            --max-tokens 768 --timeout 240 \
            --out "$OUT/econ_smoke.jsonl" --summary "$OUT/econ_smoke.md" > "$OUT/econ_smoke.log" 2>&1
        ECON_RC=$?
        cat "$OUT/econ_smoke.log"
        log "econ_eval.py smoke rc=$ECON_RC"
    fi
fi

smu_clean
journalctl --user -u dsv41-cand-abl.service --no-pager -o cat > "$OUT/cand_journal_full.log" 2>&1 || true
log "Candidate phase finished (gates rc=$GATES_RC). Trap will now restore production."
echo "$T_START $T_READY $(date +%s)" > "$OUT/timings.txt"
