#!/usr/bin/env bash
# Controlled loopback 64K cold-prefill window for chunk_rows=4096 prototype vs production chunk_rows=2048.
# Runs on strix4. Always restores production on exit.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
D=$HOME/loom/sched-20261220/m1
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles
BASE=http://127.0.0.1:18143
OUT=$D/pf4kwin-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_pf4kwin_dir"
ARMUNIT=dsv41-pf4k-arm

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
    systemctl --user stop "${ARMUNIT}.service" >/dev/null 2>&1 || true
    gone || log "WARN: processes lingered after stop"
    [[ -e $D/profiles.pre-pf4k ]] && cp -p "$D/profiles.pre-pf4k" "$PROF"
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

smu_clean || { log "SMU not clean at start — aborting"; exit 3; }
[[ -e $PROF ]] && cp -p "$PROF" "$D/profiles.pre-pf4k"
systemctl --user stop "$UNIT"
gone || { log "Production processes did not exit cleanly"; exit 2; }

run_arm() {
    local name=$1 bindir=$2 pf_nm=$3 order=$4
    local t_start
    t_start=$(date '+%Y-%m-%d %H:%M:%S')
    log "=== ARM $name starting (bin_dir=$bindir TF_DS_PF_NM=$pf_nm order=$order) ==="
    local envs=(
        --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4
        --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1
        --setenv=TF_DS_MAX_TOKENS_CAP=8192
        --setenv=TF_DS_ZIP_CLOCKS=1 --setenv=TF_DS_TIMELINE=1
    )
    if [[ -n $bindir ]]; then envs+=(--setenv=TF_DS_BIN_DIR="$bindir"); fi
    if [[ -n $pf_nm ]]; then envs+=(--setenv=TF_DS_PF_NM="$pf_nm"); fi
    local t0
    t0=$(date +%s)
    if ! systemd-run --user --unit="$ARMUNIT" --quiet --collect \
        -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0 \
        --working-directory="$R" "${envs[@]}" \
        "$D/pair-pf.sh" --serve-compact; then
        log "ARM $name systemd-run failed"
        return 1
    fi
    if ready_url "$BASE"; then
        log "ARM $name READY in $(( $(date +%s) - t0 ))s on loopback"
        # Warmup uses index 0, timed uses 4 fresh prompts via --order; use spares for retries
        # cold_pf_run picks retry pool from unused indices automatically.
        python3 -u "$D/cold_pf_run.py" --url "$BASE" --prompts "$D/pf_prompts2.json" \
            --order "$order" --out "$OUT/${name}.json" > "$OUT/${name}.log" 2>&1
        cat "$OUT/${name}.log" | tee -a "$OUT/window.log"
        # Native vs DSpark greedy parity on two distinct long prompts (indices 5, 6)
        python3 - "$BASE" "$D/pf_prompts2.json" > "$OUT/${name}_draft_parity.log" 2>&1 <<'EOF'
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
    t_d = gen(ids, True)
    t_n = gen(ids, False)
    same = (t_d == t_n)
    ok += int(same)
    print(f'prompt idx={idx} 16K draft_vs_native_match={same} draft={t_d[:50]!r}', flush=True)
print(f'DRAFT_PARITY {ok}/2')
assert ok == 2, 'draft vs native mismatch on 4k chunk build'
EOF
        echo "draft parity rc=$? -> $(tail -1 "$OUT/${name}_draft_parity.log")" | tee -a "$OUT/window.log"
    else
        log "ARM $name FAILED readiness"
        journalctl --user --no-pager -o cat --since "$t_start" | tail -40 | tee -a "$OUT/window.log"
    fi
    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    gone || log "WARN arm $name processes lingered"
    journalctl --user --no-pager -o cat --since "$t_start" | grep -E '"zip_clocks"|"tl": "slice"|prompt cache:|done ' > "$OUT/${name}_journal.txt" || true
    sleep 5
}

run_arm P1_chunk2048_base ""  "" 1,2,3,4
run_arm P2_chunk4096_nm128 "loom/sched-20261220/bin-pf4k" "128" 2,3,4,1
run_arm P3_chunk4096_nm64  "loom/sched-20261220/bin-pf4k" "64"  3,4,1,2

log "All arms complete; exiting to restore production."
exit 0
