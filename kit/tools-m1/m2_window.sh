#!/usr/bin/env bash
# Chain after Stage A unit finishes on strix4, then run M2 loopback A/B window and restore production M1.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
D=$HOME/loom/sched-20261220/m1
SD=$HOME/loom/sched-20261220/stageA
M2B=$HOME/loom/sched-20261220/bin-m2
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
OUT=$D/m2win-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_m2_window_dir"
BASE=http://127.0.0.1:18143
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

gone() {
    for k in $(seq 45); do
        if ! pgrep -x 'tensorfold-nati|tf-dsv41-lanes' >/dev/null && ! ssh -T -o BatchMode=yes strix3 "pgrep -x 'tensorfold-nati|tf-dsv41-lanes'" >/dev/null; then return 0; fi
        sleep 2
    done
    return 1
}
ready_cand() {
    for k in $(seq 120); do
        if curl -fs --max-time 2 "$BASE/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    return 1
}
ready_prod() {
    for k in $(seq 150); do
        if curl -fs --max-time 2 http://192.168.88.240:18091/health 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    return 1
}
smu_clean() {
    local n4 n3
    n4=$(journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l) || n4=0
    n3=$(ssh -T -o BatchMode=yes strix3 "journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l" 2>/dev/null || echo 1)
    log "SMU No response counts: strix4=$n4 strix3=$n3"
    [[ $n4 -eq 0 && $n3 -eq 0 ]]
}

restore_prod() {
    log "Restoring production (promoted M1) :18091..."
    systemctl --user stop dsv41-m2-cand.service dsv41-m2-base.service 2>/dev/null || true
    gone
    [[ -e $D/profiles.pre-m2win ]] && cp -p "$D/profiles.pre-m2win" "$PROF"
    systemctl --user start "$UNIT"
    if ready_prod; then
        log "Production restored and READY"
        (cd "$R/host/zig-out/native-hip/bin" && sha256sum tensorfold-native tf-dsv41-lanes) > "$OUT/restored_prod_hashes.txt"
        cat "$OUT/restored_prod_hashes.txt"
    else
        log "ERROR: production did not become ready!"
    fi
}
trap restore_prod EXIT INT TERM

# 1. Wait until Stage A unit is finished (poll systemd is-active, no GPU work)
log "Waiting for dsv41-stageA-econ.service to finish..."
for i in $(seq 1440); do
    if ! systemctl --user is-active --quiet dsv41-stageA-econ.service; then break; fi
    sleep 5
done
if systemctl --user is-active --quiet dsv41-stageA-econ.service; then
    log "Stage A still active after 2h wait; NOT starting M2 window. Exiting."
    exit 3
fi
log "Stage A unit completed. Starting M2 loopback A/B window."
smu_clean

[[ -e $PROF ]] && cp -p "$PROF" "$D/profiles.pre-m2win"
systemctl --user stop "$UNIT"
gone || { log "production processes did not exit"; exit 2; }

# 2. Baseline (current promoted M1 binaries in $ROOT) on loopback via $D/pair-m1.sh (bin_dir default -> $root binaries)
log "Phase 1: M1 baseline prefill on loopback..."
systemd-run --user --quiet --unit=dsv41-m2-base --collect \
    -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0 \
    --working-directory="$R" \
    --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4 \
    --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1 \
    --setenv=TF_DS_MAX_TOKENS_CAP=8192 \
    "$D/pair-m1.sh" --serve-compact
if ready_cand; then
    log "M1 baseline ready on loopback; running prefill_bench..."
    python3 -u "$D/prefill_bench.py" --url "$BASE" --model dsv41-1214-loom-ab \
        --doc2k "$D/doc_2000.txt" --doc32k "$D/doc_32000.txt" --reps 5 --out "$OUT/prefill_m1_base.json" \
        > "$OUT/prefill_m1_base.log" 2>&1
    cat "$OUT/prefill_m1_base.log"
else
    log "M1 baseline loopback failed readiness"
fi
systemctl --user stop dsv41-m2-base.service 2>/dev/null || true
gone || log "M1 base processes lingered"

# 3. M2 candidate (bin-m2) on loopback
log "Phase 2: M2 candidate (WMMA Engram GEMM) prefill + parity on loopback..."
systemd-run --user --quiet --unit=dsv41-m2-cand --collect \
    -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0 \
    --working-directory="$R" \
    --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4 \
    --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1 \
    --setenv=TF_DS_L2_DIR=loom/deepseek-v4.1-flash-1214-18091/adapters/tiny-erc3 \
    --setenv=TF_DS_BIN_DIR=loom/sched-20261220/bin-m2 \
    --setenv=TF_DS_MAX_TOKENS_CAP=8192 \
    "$D/pair-m1.sh" --serve-compact
if ready_cand; then
    log "M2 candidate ready on loopback; running prefill_bench and L1 parity..."
    python3 -u "$D/prefill_bench.py" --url "$BASE" --model dsv41-1214-loom-ab \
        --doc2k "$D/doc_2000.txt" --doc32k "$D/doc_32000.txt" --reps 5 --out "$OUT/prefill_m2.json" \
        > "$OUT/prefill_m2.log" 2>&1
    cat "$OUT/prefill_m2.log"
    python3 -u "$D/l1_parity_probes.py" verify --url "$BASE" --file "$D/pre_upgrade_L1_token_hashes.json" \
        > "$OUT/m2_l1_parity.log" 2>&1 || true
    tail -40 "$OUT/m2_l1_parity.log"
    # Check all 4 models respond cleanly on M2 candidate
    python3 - "$BASE" > "$OUT/m2_smoke4.log" 2>&1 <<'EOF'
import sys, json, urllib.request
base = sys.argv[1]
for m in ['dsv41-1214-loom-ab', 'dsv41-1214-loom-ab-efficient', 'dsv41-1214-loom-ab-wide-t1', 'dsv41-1214-loom-ab-max']:
    b = dict(model=m, messages=[dict(role='user', content='Write a short 4-line poem about the sea.')],
             max_tokens=96, temperature=0, draft=True, chat_template_kwargs={'thinking': False, 'enable_thinking': False})
    r = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(b).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=60) as resp:
        o = json.load(resp)
    print(m, o['choices'][0]['finish_reason'], repr((o['choices'][0]['message'].get('content') or '')[:100]))
EOF
    cat "$OUT/m2_smoke4.log"
else
    log "M2 candidate loopback FAILED readiness"
    journalctl --user --no-pager -o cat --since "-5 min" | grep -E "pair-m1|error|Error|died" | tail -30
fi
systemctl --user stop dsv41-m2-cand.service 2>/dev/null || true
log "Phase 2 candidate stopped; running exit trap to restore production..."
touch "$OUT/WINDOW_DONE"
