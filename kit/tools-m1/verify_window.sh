#!/usr/bin/env bash
# Final M1 verification window: candidate on loopback :18143 -> gates, speed, econ smoke, mix isolation -> restore prod.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
D=$HOME/loom/sched-20261220/m1
OUT=$D/verify-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_verify_dir"
BASE=http://127.0.0.1:18143
MODELS_CAND="dsv41-1214-loom-ab,dsv41-1214-loom-ab-efficient,dsv41-1214-loom-ab-wide-t1,dsv41-1214-loom-ab-max"

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

restore() {
    log "Saving candidate logs and restoring production :18091 ..."
    journalctl --user --no-pager -o cat --since "@$T_START" 2>/dev/null | grep -E "pair-m1|lanes:|tensorfold\]" > "$OUT/cand_journal_filtered.log" || true
    bash "$D/cand-m1-run.sh" restore-prod > "$OUT/restore_prod.log" 2>&1
    rc=$?
    cat "$OUT/restore_prod.log"
    log "restore-prod rc=$rc"
}
trap restore EXIT INT TERM

T_START=$(date +%s)
log "Starting M1 candidate (verifyProfiles profile-2 fix build) ..."
if ! bash "$D/cand-m1-run.sh" start > "$OUT/cand_start.log" 2>&1; then
    cat "$OUT/cand_start.log"
    log "Candidate failed to start"
    exit 2
fi
cat "$OUT/cand_start.log"
log "Candidate READY after $(( $(date +%s) - T_START ))s"

log "Running M1 functional gates (§7, all 5 gates) ..."
python3 -u "$D/m1_gates.py" --url "$BASE" --pre-l1 "$D/pre_upgrade_L1_token_hashes.json" \
    --l1-script "$D/l1_parity_probes.py" --out "$OUT/gates_result.json" > "$OUT/gates.log" 2>&1
GATES_RC=$?
cat "$OUT/gates.log"
log "m1_gates.py rc=$GATES_RC"

if curl -fs --max-time 3 "$BASE/health" >/dev/null 2>&1; then
    log "Running candidate speed snapshot ..."
    python3 -u "$D/speed_snapshot.py" --url "$BASE" --models "$MODELS_CAND" --reps 3 \
        --out "$OUT/cand_speed.json" > "$OUT/cand_speed.log" 2>&1
    cat "$OUT/cand_speed.log"

    log "Running econ_eval.py smoke ..."
    PYTHONPATH="$D:$HOME/loom/deepseek-v4.1-flash-1214-18091" python3 -u "$D/econ_eval.py" \
        --url "$BASE" --models "$MODELS_CAND" \
        --panel "$D/panel_smoke.json" --limit 4 --quartets 4 --thinking on --reasoning-effort 75 \
        --max-tokens 768 --timeout 240 \
        --out "$OUT/econ_smoke.jsonl" --summary "$OUT/econ_smoke.md" > "$OUT/econ_smoke.log" 2>&1
    tail -8 "$OUT/econ_smoke.log"

    if curl -fs --max-time 3 "$BASE/health" >/dev/null 2>&1; then
        log "Running full mix_isolate (10 scenarios) ..."
        python3 -u "$D/mix_isolate.py" --url "$BASE" --out "$OUT/cand_mix.json" > "$OUT/cand_mix.log" 2>&1
        cat "$OUT/cand_mix.log"
    fi
fi
