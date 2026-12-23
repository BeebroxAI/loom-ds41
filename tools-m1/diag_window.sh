#!/usr/bin/env bash
# Diagnostic window: (A) baseline binary mixed-profile concurrency control, (B) candidate speed + econ smoke + mix isolation.
# Runs on strix4 under transient systemd unit. Trap restores production.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
D=$HOME/loom/sched-20261220/m1
OUT=$D/diag-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_diag_dir"
BASE=http://127.0.0.1:18143

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
gone() {
    for k in $(seq 45); do
        if ! pgrep -x 'tensorfold-nati|tf-dsv41-lanes' >/dev/null && ! ssh -o BatchMode=yes strix3 "pgrep -x 'tensorfold-nati|tf-dsv41-lanes'" >/dev/null; then return 0; fi
        sleep 2
    done
    return 1
}
ready_loop() {
    for k in $(seq 120); do
        if curl -fs --max-time 2 "$BASE/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    return 1
}
restore() {
    log "Restoring production :18091 ..."
    bash "$D/cand-m1-run.sh" restore-prod > "$OUT/restore_prod.log" 2>&1
    rc=$?
    cat "$OUT/restore_prod.log"
    log "restore-prod rc=$rc"
}
trap restore EXIT INT TERM

# Prepare baseline pair script (original baseline pair.sh with bin_dir pointed at baseline bin/)
cat > "$D/pair-base-m1.sh" <<'EOF'
EOF
python3 - "$D/pair-base-m1.sh" <<'EOF'
import sys, os
home = os.path.expanduser('~')
s = open(f'{home}/loom/rollback-pre-tinyerc3-20261223/pair.sh').read()
assert 'BIN=$root/host/zig-out/native-hip/bin' in s
s = s.replace('BIN=$root/host/zig-out/native-hip/bin', 'BIN=$HOME/loom/sched-20261220/bin')
s = s.replace('SERVE_HOST=127.0.0.1 SERVE_PORT=18143 MAX_TOKENS=256 TOP_K_MAX=0',
              'SERVE_HOST=127.0.0.1 SERVE_PORT=18143 MAX_TOKENS=8192 TOP_K_MAX=0')
open(sys.argv[1], 'w').write(s)
os.chmod(sys.argv[1], 0o755)
EOF

log "=== PART A: baseline binary control on loopback ==="
systemctl --user stop dsv41-cand-abl.service 2>/dev/null || true
systemctl --user stop dsv41-1214-loom-ab.service
gone || { log "production processes did not exit"; exit 1; }
log "production stopped for baseline control"
T0=$(date +%s)
systemd-run --user --quiet --unit=dsv41-diag-base --collect \
    -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0 \
    --working-directory="$HOME/loom/deepseek-v4.1-flash-1214-18091" \
    --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4 \
    --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1 \
    "$D/pair-base-m1.sh" --serve-compact
if ready_loop; then
    log "baseline ready after $(( $(date +%s) - T0 ))s"
    python3 -u "$D/mix_isolate.py" --url "$BASE" --out "$OUT/base_mix.json" > "$OUT/base_mix.log" 2>&1
    cat "$OUT/base_mix.log"
else
    log "baseline did not become ready on loopback"
    journalctl --user --no-pager -o cat --since "-4 min" | grep -E "pair-base|die|error|Error|preflight" | tail -30
fi
systemctl --user stop dsv41-diag-base.service 2>/dev/null || true
gone || log "WARNING: processes lingered after stopping diag-base"

log "=== PART B: candidate binary measurements and mix isolation ==="
if bash "$D/cand-m1-run.sh" start > "$OUT/cand_start.log" 2>&1; then
    tail -6 "$OUT/cand_start.log"
    MODELS_CAND="dsv41-1214-loom-ab,dsv41-1214-loom-ab-efficient,dsv41-1214-loom-ab-wide-t1,dsv41-1214-loom-ab-max"
    log "Running candidate speed snapshot (4 profiles, clean solo) ..."
    python3 -u "$D/speed_snapshot.py" --url "$BASE" --models "$MODELS_CAND" --reps 3 \
        --out "$OUT/cand_speed.json" > "$OUT/cand_speed.log" 2>&1
    cat "$OUT/cand_speed.log"

    log "Running econ_eval.py smoke (fixed model field) ..."
    PYTHONPATH="$D:$HOME/loom/deepseek-v4.1-flash-1214-18091" python3 -u "$D/econ_eval.py" \
        --url "$BASE" --models "$MODELS_CAND" \
        --panel "$D/panel_smoke.json" --limit 4 --quartets 4 --thinking on --reasoning-effort 75 \
        --max-tokens 768 --timeout 240 \
        --out "$OUT/econ_smoke.jsonl" --summary "$OUT/econ_smoke.md" > "$OUT/econ_smoke.log" 2>&1
    tail -25 "$OUT/econ_smoke.log"

    if curl -fs --max-time 3 "$BASE/health" >/dev/null 2>&1; then
        log "Running candidate mix_isolate ..."
        python3 -u "$D/mix_isolate.py" --url "$BASE" --out "$OUT/cand_mix.json" > "$OUT/cand_mix.log" 2>&1
        cat "$OUT/cand_mix.log"
    fi
else
    log "Candidate start failed in Part B"
    cat "$OUT/cand_start.log"
fi
