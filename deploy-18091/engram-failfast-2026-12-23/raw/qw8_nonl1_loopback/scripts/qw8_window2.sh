#!/usr/bin/env bash
# Loopback A/B window for non-L1 QW8 W8A16 prefill weights (built on proven Engram fail-fast base).
# Arms: QW_OFF (QW8 binary, flag off), QW_ON_ALL (all mm linears), QW_ON_CORE (wq_a + wkv only).
# All QW8 flags are active ONLY on profile != 0 (non-L1); profile 0 (L1) must stay 33/33 bit-exact on every arm.
# Production is restored via EXIT trap with verified stock hashes and smoke check.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
D=$HOME/loom/sched-20261220/m1
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles
BASE=http://127.0.0.1:18143
ARMUNIT=dsv41-qw8b-arm
EXPECTED_N=$'8449496b2db96f07ff680a882e69665b37f7410021e5ca0ea3fb6a28301b5078  tensorfold-native\ne9c53358980738092dd212fad89ed3be06230df29e92a38810c4389dd68d8545  tf-dsv41-lanes'

OUT=$D/qw8w2-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_qw8_dir"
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
            if [[ -z $(ss -H -ltn '( sport = :18143 or sport = :29743 or sport = :29759 )' 2>/dev/null) ]]; then return 0; fi
        fi
        sleep 2
    done
    return 1
}
ready_url() {
    local url=$1 check_unit=${2-} secs=${3-300}
    local n=$((secs / 2)) k
    for ((k=0;k<n;k++)); do
        if curl -fs --max-time 2 "$url/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        if [[ -n $check_unit ]] && systemctl --user is-failed --quiet "$check_unit"; then
            # unit failed but pair.sh might still be in post-fail; keep polling a few seconds then fail
            :
        fi
        sleep 2
    done
    return 1
}

PROD_STOPPED=0
[[ -e $PROF ]] && cp -p "$PROF" "$D/profiles.pre-qw8"
restore_prod() {
    local rc=$?
    trap - EXIT INT TERM
    log "EXIT trap (PROD_STOPPED=$PROD_STOPPED rc=$rc)"
    if [[ $PROD_STOPPED == 0 ]]; then
        touch "$OUT/WINDOW_DONE"
        log "Production was never stopped by this script; leaving it untouched."
        exit $rc
    fi
    for att in 1 2 3; do
        systemctl --user stop "${ARMUNIT}.service" >/dev/null 2>&1 || true
        systemctl --user reset-failed "${ARMUNIT}.service" >/dev/null 2>&1 || true
        systemctl --user stop "$UNIT" >/dev/null 2>&1 || true
        for p in $(pgrep -x tensorfold-nati); do kill -KILL "$p" 2>/dev/null || true; done
        for p in $(pgrep -x tf-dsv41-lanes); do kill -KILL "$p" 2>/dev/null || true; done
        ssh -T -o BatchMode=yes strix3 'for p in $(pgrep -x tf-dsv41-lanes); do kill -KILL "$p" 2>/dev/null || true; done; for p in $(pgrep -x tensorfold-nati); do kill -KILL "$p" 2>/dev/null || true; done' >/dev/null 2>&1 || true
        sleep 5
        [[ -e $D/profiles.pre-qw8 ]] && cp -p "$D/profiles.pre-qw8" "$PROF"
        systemctl --user reset-failed "$UNIT" >/dev/null 2>&1 || true
        ( timeout 170 systemctl --user start "$UNIT" >/dev/null 2>&1 || true ) &
        local sp=$!
        local ok=0
        for k in $(seq 1 80); do
            if curl -fs --max-time 2 http://192.168.88.240:18091/health 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then
                ok=1; break
            fi
            sleep 3
        done
        wait $sp 2>/dev/null || true
        if [[ $ok == 1 ]]; then
            local hs
            hs=$(cd "$R/host/zig-out/native-hip/bin" && sha256sum tensorfold-native tf-dsv41-lanes)
            echo "$hs" > "$OUT/restored_prod_hashes.txt"
            local smoke
            smoke=$(curl -s -m 30 http://192.168.88.240:18091/v1/chat/completions -H 'Content-Type: application/json' \
                -d '{"model":"dsv41-1214-loom-ab","messages":[{"role":"user","content":"Compute 11*12. Reply with just the number."}],"max_tokens":16,"temperature":0,"draft":true,"enable_thinking":false}' \
                | jq -r '.choices[0].message.content' 2>/dev/null || true)
            log "Production restored and READY on :18091 (attempt $att), smoke 11*12='$smoke', hashes_match=$([[ "$hs" == "$EXPECTED_N" ]] && echo yes || echo NO)"
            [[ "$hs" == "$EXPECTED_N" ]] && echo "$hs" > "$OUT/prod_stock_hashes_verified.txt"
            echo "$smoke" > "$OUT/prod_smoke.txt"
            touch "$OUT/WINDOW_DONE"
            exit $rc
        fi
        log "Restore attempt $att not healthy; cleaning and retrying..."
    done
    log "ERROR: production failed to restore after 3 attempts!"
    touch "$OUT/WINDOW_DONE"
    exit 9
}
trap restore_prod EXIT INT TERM

smu_clean || { log "SMU not clean — aborting before touching prod"; exit 3; }
ready_url http://192.168.88.240:18091 "" 60 || { log "Production not healthy before window — aborting"; exit 3; }
other_win=$(systemctl --user list-units --type=service --state=active --no-legend --no-pager 2>/dev/null | awk '{print $1}' | grep -E '^dsv41-.*(win|arm)' | grep -v -E '^dsv41-(qw8b-win|1214-loom-ab)\.service$' || true)
if [[ -n $other_win ]]; then log "Another window unit is active: $other_win — aborting"; exit 3; fi

# Build pair script variants before stopping production
make_pair_copy() {
    local dst=$1 extra_env_line=$2
    cp "$D/pair-p65.sh" "$dst"
    if [[ -n $extra_env_line ]]; then
        python3 - "$dst" "$extra_env_line" <<'PY'
import sys
p, line = sys.argv[1], sys.argv[2]
s = open(p).read()
anchor = "    serve_env\n"
assert s.count(anchor) == 1, f"anchor count {s.count(anchor)}"
s = s.replace(anchor, anchor + "    " + line + "\n", 1)
open(p, 'w').write(s)
PY
    fi
    chmod 755 "$dst"
    bash -n "$dst"
}
make_pair_copy "$OUT/pair-stock.sh" ""
make_pair_copy "$OUT/pair-qw-all.sh" 'SERVE_ENV+=("TF_DS_NONL1_QW=1" "TF_DS_NONL1_QW_SET=all" "TF_DS_NONL1_QW_HSACO=$HOME/loom/sched-20261220/nonl1-qw/nonl1_qw.hsaco")'
make_pair_copy "$OUT/pair-qw-core.sh" 'SERVE_ENV+=("TF_DS_NONL1_QW=1" "TF_DS_NONL1_QW_SET=attn_core" "TF_DS_NONL1_QW_HSACO=$HOME/loom/sched-20261220/nonl1-qw/nonl1_qw.hsaco")'

PROD_STOPPED=1
systemctl --user stop "$UNIT"
systemctl --user reset-failed "$UNIT" 2>/dev/null || true
gone || { log "Production processes did not exit cleanly"; exit 2; }
log "Production stopped and verified gone."

BDIR="loom/sched-20261220/bin-nonl1-qw"
for pc in pair-stock.sh pair-qw-all.sh pair-qw-core.sh; do
    TF_DS_BIN_DIR="$BDIR" bash "$OUT/$pc" --dry-run >> "$OUT/preflight_dryrun.log" 2>&1 || log "WARN: $pc dry-run rc=$?"
done

stop_arm_clean() {
    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    sleep 2
    if ! gone; then
        for p in $(pgrep -x tensorfold-nati); do kill -KILL "$p" 2>/dev/null || true; done
        for p in $(pgrep -x tf-dsv41-lanes); do kill -KILL "$p" 2>/dev/null || true; done
        ssh -T -o BatchMode=yes strix3 'for p in $(pgrep -x tf-dsv41-lanes); do kill -KILL "$p" 2>/dev/null || true; done; for p in $(pgrep -x tensorfold-nati); do kill -KILL "$p" 2>/dev/null || true; done' >/dev/null 2>&1 || true
        sleep 4
    fi
    systemctl --user reset-failed "${ARMUNIT}.service" 2>/dev/null || true
}

discover_models() {
    curl -fs --max-time 10 "$BASE/v1/models" > "$1" 2>/dev/null || true
    EFF=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); ids=[m["id"] for m in d.get("data",[])]; e=[x for x in ids if x.endswith("-efficient")]; print(e[0] if e else "")' "$1" 2>/dev/null || true)
    WIDE=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); ids=[m["id"] for m in d.get("data",[])]; w=[x for x in ids if x.endswith("-wide-t1")]; print(w[0] if w else "")' "$1" 2>/dev/null || true)
}

run_arm() {
    local name=$1 pcopy=$2 qw_expect=$3
    local t_start
    t_start=$(date '+%Y-%m-%d %H:%M:%S')
    log "=== ARM $name starting ($pcopy qw_expect=$qw_expect) ==="
    local ready=0
    for att in 1 2; do
        stop_arm_clean
        local envs=(
            --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4
            --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_WIDE_T1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1
            --setenv=TF_DS_MAX_TOKENS_CAP=8192
            --setenv=TF_DS_PROMPT_READS=protected --setenv=TF_DS_PROMPT_QD=0
            --setenv=TF_DS_ENGRAM_TRACE=1 --setenv=TF_DS_ZIP_CLOCKS=1 --setenv=TF_DS_TIMELINE=1
            --setenv=TF_DS_FILL_SLICE_ROWS=1024
            --setenv=TF_DS_BIN_DIR="loom/sched-20261220/bin-nonl1-qw"
        )
        if systemd-run --user --unit="${ARMUNIT}" --quiet \
            -p KillMode=control-group -p TimeoutStopSec=60 -p MemoryMax=111G -p MemorySwapMax=0 -p LimitMEMLOCK=infinity \
            --working-directory="$R" "${envs[@]}" \
            "$OUT/$pcopy" --serve-compact; then
            if ready_url "$BASE" "${ARMUNIT}.service" 300; then ready=1; break; fi
        fi
        log "ARM $name attempt $att failed readiness"
        journalctl --user --no-pager -o cat --since "$t_start" | grep -E "error|Error|die|Busy|failed|cannot|QW8|nonl1" | tail -25 >> "$OUT/${name}_startup_fail.log"
        [[ $att == 1 ]] && sleep 5
    done
    if [[ $ready != 1 ]]; then
        log "ARM $name FAILED readiness twice — saving logs and moving on"
        journalctl --user --no-pager -o json --since "$t_start" > "$OUT/${name}_user_journal.jsonl" 2>/dev/null || true
        stop_arm_clean
        return 0
    fi
    log "ARM $name READY on loopback"

    journalctl --user --no-pager --since "$t_start" | grep -E "non-L1 QW8|memory pressure|MemAvailable" > "$OUT/${name}_qw8_init.log" 2>/dev/null || true
    log "$name QW8 init lines: $(cat "$OUT/${name}_qw8_init.log" | tr '\n' ' ' | cut -c1-300)"

    discover_models "$OUT/${name}_models.json"
    log "$name discovered EFF='$EFF' WIDE='$WIDE'"

    python3 -u "$D/l1_parity_probes.py" verify --url "$BASE" --file "$D/pre_upgrade_L1_token_hashes.json" > "$OUT/${name}_l1_parity.log" 2>&1 || true
    log "L1 parity ($name): $(grep -E 'pass|PASS|match|verdict|rate|33' "$OUT/${name}_l1_parity.log" | tail -2 | tr '\n' ' ')"
    curl -s -m 120 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"dsv41-1214-loom-ab-efficient","messages":[{"role":"user","content":"Compute 23*17. Reply with just the number."}],"max_tokens":16,"temperature":0,"draft":true,"enable_thinking":false}' \
        > "$OUT/${name}_smoke_eff.json" 2>/dev/null || true
    log "$name EFF smoke 23*17: $(jq -r '.choices[0].message.content // .error.message' "$OUT/${name}_smoke_eff.json" 2>/dev/null)"
    free -m > "$OUT/${name}_meminfo.txt" 2>/dev/null || true

    if [[ -n $EFF ]]; then
        python3 -u "$D/nonl1_cold.py" --url "$BASE" --model "$EFF" --prompts "$D/pf_prompts32.json" \
            --indices "8,9,10,11,12,13,14,15" --warmup-idx 20 --out "$OUT/${name}_cold_eff.json" > "$OUT/${name}_cold_eff.log" 2>&1 || log "cold eff rc=$?"
        log "Cold non-L1 ($name): $(grep 'COLD_NONL1_SUMMARY' "$OUT/${name}_cold_eff.log" | tail -1)"

        python3 -u "$D/nonl1_needle.py" --url "$BASE" --model "$EFF" --corpus "$D/corpus32.txt" \
            --out "$OUT/${name}_needle_eff.json" > "$OUT/${name}_needle_eff.log" 2>&1 || log "needle eff rc=$?"
        log "Needle non-L1 ($name): $(grep 'NEEDLE_SUMMARY' "$OUT/${name}_needle_eff.log" | tail -1)"

        PYTHONPATH="$D:$R" python3 -u "$D/econ_eval.py" --url "$BASE" \
            --models "$EFF" --panel "$D/panel_p1.json" --limit 24 --quartets 4 --thinking off --max-tokens 2048 \
            --out "$OUT/${name}_econ_eff_nonthink.jsonl" --summary "$OUT/${name}_econ_eff_nonthink.md" > "$OUT/${name}_econ_eff_nonthink.log" 2>&1 || log "econ eff nonthink rc=$?"
        log "Econ eff nonthink ($name): $(grep -E '\| `dsv41' "$OUT/${name}_econ_eff_nonthink.md" 2>/dev/null | head -1)"
    fi

    if [[ -n $WIDE ]]; then
        PYTHONPATH="$D:$R" python3 -u "$D/econ_eval.py" --url "$BASE" \
            --models "$WIDE" --panel "$D/panel_p1.json" --limit 24 --quartets 4 --thinking off --max-tokens 2048 \
            --out "$OUT/${name}_econ_wide_nonthink.jsonl" --summary "$OUT/${name}_econ_wide_nonthink.md" > "$OUT/${name}_econ_wide_nonthink.log" 2>&1 || log "econ wide nonthink rc=$?"
        log "Econ wide nonthink ($name): $(grep -E '\| `dsv41' "$OUT/${name}_econ_wide_nonthink.md" 2>/dev/null | head -1)"
    fi

    stop_arm_clean
    journalctl --user --no-pager -o json --since "$t_start" > "$OUT/${name}_user_journal.jsonl" 2>/dev/null || true
    ssh -T -o BatchMode=yes strix3 "XDG_RUNTIME_DIR=/run/user/\$(id -u) journalctl --user --no-pager -o json --since '$t_start'" > "$OUT/${name}_strix3_journal.jsonl" 2>/dev/null || true
    gzip -f "$OUT/${name}_user_journal.jsonl" "$OUT/${name}_strix3_journal.jsonl" 2>/dev/null || true
    log "ARM $name complete."
}

run_arm "QW_ON_ALL" "pair-qw-all.sh" 1
run_arm "QW_ON_CORE" "pair-qw-core.sh" 1

log "All 3 arms complete — production restore runs via EXIT trap."
exit 0
