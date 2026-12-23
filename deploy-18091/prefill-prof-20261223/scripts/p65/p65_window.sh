#!/usr/bin/env bash
# Loopback A/B window for P6 (chunk_rows=4096 nm=64 native place/gate) and P5 (LDS-union bit-exact sparse_attn).
# 2x2 arms plus an early and late M2 production baseline. Production restored via EXIT trap on every exit.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
D=$HOME/loom/sched-20261220/m1
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles
BASE=http://127.0.0.1:18143
ARMUNIT=dsv41-p65-arm
P5KIT=/var/tmp/dsv41-p65-kit
P5SHA=${P5KIT_SHA:?set P5KIT_SHA to candidate kit manifest sha256}

OUT=$D/p65win-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_p65win_dir"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/window.log"; }

smu_clean() {
    local n4 n3
    n4=$(journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l) || n4=0
    n3=$(ssh -T -o BatchMode=yes strix3 "journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l" 2>/dev/null || echo 99)
    log "SMU No response: strix4=$n4 strix3=$n3"
    [[ $n4 -eq 0 && $n3 -eq 0 ]]
}
gone() {
    for _ in $(seq 40); do
        if ! pgrep -x 'tensorfold-nati' >/dev/null && ! pgrep -x 'tf-dsv41-lanes' >/dev/null && \
           ssh -T -o BatchMode=yes strix3 '! pgrep -x "tensorfold-nati" >/dev/null && ! pgrep -x "tf-dsv41-lanes" >/dev/null'; then
            if [[ -z $(ss -H -ltn '( sport = :18143 or sport = :29743 or sport = :29759 )' 2>/dev/null) ]]; then return 0; fi
        fi
        sleep 2
    done
    return 1
}
ready_url() {
    local url=$1 check_unit=${2-}
    for _ in $(seq 150); do
        if curl -fs --max-time 2 "$url/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        if [[ -n $check_unit ]] && systemctl --user is-failed --quiet "$check_unit"; then return 1; fi
        sleep 2
    done
    return 1
}

PROD_STOPPED=0
[[ -e $PROF ]] && cp -p "$PROF" "$D/profiles.pre-p65"
restore_prod() {
    local rc=$?
    trap - EXIT INT TERM
    log "EXIT trap (PROD_STOPPED=$PROD_STOPPED rc=$rc): cleaning up and restoring..."
    touch "$OUT/.stop_arm" 2>/dev/null || true
    systemctl --user stop "${ARMUNIT}.service" >/dev/null 2>&1 || true
    systemctl --user reset-failed "${ARMUNIT}.service" >/dev/null 2>&1 || true
    if [[ $PROD_STOPPED == 0 ]]; then
        touch "$OUT/WINDOW_DONE"
        log "Production was never stopped by this script."
        exit $rc
    fi
    sleep 3
    gone || log "WARN: processes lingered after stop"
    [[ -e $D/profiles.pre-p65 ]] && cp -p "$D/profiles.pre-p65" "$PROF"
    systemctl --user reset-failed "$UNIT" >/dev/null 2>&1 || true
    systemctl --user start "$UNIT" >/dev/null 2>&1 || true
    if ready_url http://192.168.88.240:18091; then
        log "Production restored and READY on :18091"
        (cd "$R/host/zig-out/native-hip/bin" && sha256sum tensorfold-native tf-dsv41-lanes) > "$OUT/restored_prod_hashes.txt"
        cat "$OUT/restored_prod_hashes.txt" >> "$OUT/window.log"
    else
        log "ERROR: production failed to become ready!"
    fi
    touch "$OUT/WINDOW_DONE"
    log "Window finished (rc=$rc). Dir: $OUT"
    exit $rc
}
trap restore_prod EXIT INT TERM

smu_clean || { log "SMU not clean — aborting before touching prod"; exit 3; }
ready_url http://192.168.88.240:18091 || { log "Production not healthy before window — aborting"; exit 3; }
# Refuse to run alongside any other window/chain script on strix4
other_win=$(systemctl --user list-units --type=service --state=active --no-legend --no-pager 2>/dev/null | awk '{print $1}' | grep -E '^dsv41-.*(win|arm)|^pf.*win' | grep -v -E '^dsv41-(p65-win|1214-loom-ab)\.service$' || true)
if [[ -n $other_win ]]; then log "Another window unit is active: $other_win — aborting"; exit 3; fi

PROD_STOPPED=1
systemctl --user stop "$UNIT"
systemctl --user reset-failed "$UNIT" 2>/dev/null || true
gone || { log "Production processes did not exit cleanly"; exit 2; }
log "Production stopped and verified gone."

# Offline variable-binding and --dry-run preflight on loopback without touching production
cp "$D/pair-p65.sh" "$OUT/pair-p65.sh"
chmod 755 "$OUT/pair-p65.sh"
bash -n "$OUT/pair-p65.sh" || exit 9
if ! bash "$OUT/pair-p65.sh" --dry-run > "$OUT/preflight_dryrun.log" 2>&1; then
    log "pair-p65.sh --dry-run preflight FAILED (with overrides) — aborting without stopping production"
    tail -30 "$OUT/preflight_dryrun.log" | tee -a "$OUT/window.log"
    exit 9
fi
if ! TF_DS_SLOT_KIB_VAL=45056 TF_DS_KIT_OVERRIDE="$P5KIT" TF_DS_KIT_SHA="$P5SHA" bash "$OUT/pair-p65.sh" --dry-run >> "$OUT/preflight_dryrun.log" 2>&1; then
    log "pair-p65.sh --dry-run preflight FAILED (with kit/slot overrides) — aborting without stopping production"
    tail -30 "$OUT/preflight_dryrun.log" | tee -a "$OUT/window.log"
    exit 9
fi
log "Preflight dry-run passed for stock and override env."


run_arm() {
    local name=$1 bindir=$2 kitdir=$3 slot_kib=$4 order=$5 widx=$6 cidx=$7
    local t_start
    t_start=$(date '+%Y-%m-%d %H:%M:%S')
    log "=== ARM $name starting (bin=$bindir kit=$kitdir slot=$slot_kib order=$order) ==="
    systemctl --user stop "${ARMUNIT}.service" >/dev/null 2>&1 || true
    systemctl --user reset-failed "${ARMUNIT}.service" >/dev/null 2>&1 || true
    if ! gone; then log "FATAL: lingering processes/ports before $name — aborting window for clean restore"; exit 4; fi
    if [[ $(systemctl --user is-active "$UNIT") != inactive ]]; then log "FATAL: production unit not inactive ($UNIT) before $name — aborting"; exit 4; fi

    local envs=(
        --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4
        --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1
        --setenv=TF_DS_MAX_TOKENS_CAP=8192
        --setenv=TF_DS_PROMPT_READS=protected --setenv=TF_DS_PROMPT_QD=0
        --setenv=TF_DS_ENGRAM_TRACE=1 --setenv=TF_DS_ZIP_CLOCKS=1 --setenv=TF_DS_TIMELINE=1
        --setenv=TF_DS_FILL_SLICE_ROWS=1024
    )
    if [[ -n $bindir ]]; then envs+=(--setenv=TF_DS_BIN_DIR="$bindir"); fi
    if [[ -n $slot_kib ]]; then envs+=(--setenv=TF_DS_SLOT_KIB_VAL="$slot_kib"); fi
    if [[ -n $kitdir ]]; then
        envs+=(--setenv=TF_DS_KIT_OVERRIDE="$kitdir" --setenv=TF_DS_KIT_SHA="$P5SHA")
    fi

    if ! systemd-run --user --unit="${ARMUNIT}" --quiet \
        -p KillMode=control-group -p TimeoutStopSec=60 -p MemoryMax=111G -p MemorySwapMax=0 -p LimitMEMLOCK=infinity \
        --working-directory="$R" "${envs[@]}" \
        "$OUT/pair-p65.sh" --serve-compact; then
        log "ARM $name systemd-run failed"
        return 1
    fi
    if ! ready_url "$BASE" "${ARMUNIT}.service"; then
        log "ARM $name FAILED readiness"
        journalctl --user -u "${ARMUNIT}.service" --no-pager -o cat --since "$t_start" | grep -E "error|Error|die|Busy|failed" | tail -25 | tee -a "$OUT/window.log"
        systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
        gone || true
        exit 5
    fi
    log "ARM $name READY on loopback"

    python3 -u "$D/cold_pf_run.py" --url "$BASE" --prompts "$D/pf_prompts32.json" \
        --order "$order" --warmup-idx "$widx" --out "$OUT/${name}_cold.json" 2>&1 | tee -a "$OUT/window.log" || log "cold_pf_run rc=$?"

    python3 -u "$D/l1_parity_probes.py" verify --url "$BASE" --file "$D/pre_upgrade_L1_token_hashes.json" > "$OUT/${name}_l1_parity.log" 2>&1 || true
    log "L1 parity: $(grep -E 'pass|PASS|match|verdict|rate|33' "$OUT/${name}_l1_parity.log" | tail -2 | tr '\n' ' ')"

    python3 - "$BASE" "$D/pf_prompts32.json" > "$OUT/${name}_draft_parity.log" 2>&1 <<'EOF'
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
EOF
    log "Draft parity: $(tail -1 "$OUT/${name}_draft_parity.log")"

    python3 -u "$D/conc_one.py" --url "$BASE" --prompts "$D/pf_prompts32.json" --prefill-idx "$cidx" --out "$OUT/${name}_conc.json" > "$OUT/${name}_conc.log" 2>&1 || log "conc_one rc=$?"
    log "Conc summary: $(grep -o 'CONC_SUMMARY.*' "$OUT/${name}_conc.log" | tail -1 | cut -c1-260)"

    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    sleep 2
    if ! gone; then log "FATAL: processes lingered after $name — aborting window"; exit 6; fi
    journalctl --user --no-pager -o json --since "$t_start" > "$OUT/${name}_user_journal.jsonl" 2>/dev/null || true
    log "ARM $name complete."
}

run_arm "M2_base_a" "" "" "" "1,2,3,4,5,6" 0 29
run_arm "P6_only" "loom/sched-20261220/bin-p65" "" "45056" "8,9,10,11,12,13" 7 25
run_arm "P5_only" "" "$P5KIT" "" "15,16,17,18,19,20" 14 26
run_arm "P6_P5" "loom/sched-20261220/bin-p65" "$P5KIT" "45056" "22,23,24,25,26,27" 21 28
run_arm "M2_base_b" "" "" "" "1,2,3,4,5,6" 0 31

log "All arms complete."
exit 0
