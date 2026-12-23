#!/usr/bin/env bash
# Cold 64K prefill A/B: promoted M2 vs Engram O_DIRECT prompt weight reads (chunk_rows=2048).
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
D=$HOME/loom/sched-20261220/m1
ROOT=$HOME/loom/deepseek-v4.1-flash-1214-18091
UNIT=dsv41-1214-loom-ab.service
ARMUNIT=dsv41-pfc-arm
URL=http://127.0.0.1:18143

OUT=$D/pfcwin-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_pfcwin_dir"
exec > >(tee -a "$OUT/window.log") 2>&1
echo "[$(date +%H:%M:%S)] pf_fix window start: $OUT"

PROD_STOPPED=0
cleanup() {
    local rc=$?
    echo "[$(date +%H:%M:%S)] EXIT trap (rc=$rc PROD_STOPPED=$PROD_STOPPED)"
    touch "$OUT/.stop_arm" 2>/dev/null || true
    ssh -T -o ConnectTimeout=5 strix3 "touch /tmp/prof_s3.stop" 2>/dev/null || true
    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    sleep 4
    if [[ $PROD_STOPPED == 1 ]]; then
        systemctl --user reset-failed "$UNIT" 2>/dev/null || true
        systemctl --user start "$UNIT"
        for _ in $(seq 150); do
            if curl -fs --max-time 2 http://192.168.88.240:18091/health 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then
                echo "[$(date +%H:%M:%S)] Production restored healthy"
                break
            fi
            sleep 2
        done
    fi
    touch "$OUT/WINDOW_DONE"
}
trap cleanup EXIT

smu_clean() {
    local n4 n3
    n4=$(journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l) || n4=0
    n3=$(ssh -T -o ConnectTimeout=5 strix3 "journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l" 2>/dev/null || echo 99)
    echo "SMU No response: strix4=$n4 strix3=$n3"
    [[ $n4 -eq 0 && $n3 -eq 0 ]]
}

gone() {
    ! pgrep -x 'tensorfold-nati' >/dev/null && ! pgrep -x 'tf-dsv41-lanes' >/dev/null &&
    ssh -T -o ConnectTimeout=5 strix3 '! pgrep -x tf-dsv41-lanes >/dev/null && ! pgrep -x tensorfold-nati >/dev/null' 2>/dev/null
}

ports_clear() {
    [[ -z $(ss -H -ltn '( sport = :18143 or sport = :29743 or sport = :29759 )' 2>/dev/null) ]]
}

wait_gone() {
    local tag=${1-}
    for i in $(seq 60); do
        if gone && ports_clear; then return 0; fi
        if (( i % 10 == 0 )); then echo "[$tag] waiting for clear (i=$i)"; fi
        sleep 1
    done
    echo "[$tag] WARN: processes or ports still busy after 60s"
    return 1
}

ready_url() {
    local url=$1 u=$2
    for _ in $(seq 120); do
        if curl -fs --max-time 2 "$url/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        if systemctl --user is-failed --quiet "$u" && [[ $(systemctl --user is-active "$u") != "active" ]]; then return 1; fi
        sleep 2
    done
    return 1
}

cp "$D/pair-pfwrap.sh" "$OUT/pair-pfwrap.sh"
chmod 755 "$OUT/pair-pfwrap.sh"
bash -n "$OUT/pair-pfwrap.sh" || exit 9

smu_clean || { echo "SMU dirty — aborting before touching prod"; exit 3; }
PROD_STOPPED=1
systemctl --user stop "$UNIT"
wait_gone "stop-prod" || exit 2
echo "[$(date +%H:%M:%S)] Production stopped and verified gone."

start_samplers() {
    local tag=$1
    rm -f "$OUT/.stop_$tag"
    ssh -T -o ConnectTimeout=5 strix3 "rm -f /tmp/prof_s3.stop; nohup python3 /tmp/prof_sampler.py /tmp/prof_s3.jsonl /tmp/prof_s3.stop >/tmp/prof_s3.log 2>&1 &" 2>/dev/null
    ( python3 "$D/prof_sampler.py" "$OUT/s4_${tag}.jsonl" "$OUT/.stop_${tag}" ) &
}
stop_samplers() {
    local tag=$1
    touch "$OUT/.stop_${tag}"
    ssh -T -o ConnectTimeout=5 strix3 "touch /tmp/prof_s3.stop" 2>/dev/null || true
    sleep 1
    scp -q strix3:/tmp/prof_s3.jsonl "$OUT/s3_${tag}.jsonl" 2>/dev/null || true
}

run_arm() {
    local tag=$1 reads_mode=$2 wdirect=$3 bdir=$4 order=$5 widx=$6 slice_rows_env=${7-1024} r1plain=${8-0}
    local t_start
    t_start=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$(date +%H:%M:%S)] === ARM $tag reads=$reads_mode wdirect=$wdirect bdir=$bdir order=$order ==="
    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    systemctl --user reset-failed "${ARMUNIT}.service" 2>/dev/null || true
    wait_gone "$tag-pre" || return 1

    local envs=(
        --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=0 --setenv=TF_DS_STREAMS=4
        --setenv=TF_DS_ENABLE_TINYERC1=1 --setenv=TF_DS_ENABLE_LOOP_MAX=1
        --setenv=TF_DS_MAX_TOKENS_CAP=8192
        --setenv=TF_DS_PROMPT_READS="$reads_mode" --setenv=TF_DS_PROMPT_QD=0
        --setenv=TF_DS_ENGRAM_TRACE=1
        --setenv=TF_DS_PF_WDIRECT_VAL="$wdirect"
        --setenv=TF_DS_FILL_SLICE_ROWS="$slice_rows_env"
        --setenv=TF_DS_PF_R1PLAIN="$r1plain"
    )
    if [[ -n "$bdir" ]]; then envs+=(--setenv=TF_DS_BIN_DIR="$bdir"); fi

    if ! systemd-run --user --unit="${ARMUNIT}" --quiet \
        -p KillMode=control-group -p TimeoutStopSec=60 -p MemoryMax=111G -p MemorySwapMax=0 -p LimitMEMLOCK=infinity \
        --working-directory="$ROOT" "${envs[@]}" \
        "$OUT/pair-pfwrap.sh" --serve-compact; then
        echo "ARM $tag systemd-run failed"
        return 1
    fi
    if ! ready_url "$URL" "${ARMUNIT}.service"; then
        echo "ARM $tag FAILED readiness"
        journalctl --user -u "${ARMUNIT}.service" --no-pager -o cat --since "$t_start" | grep -E "error|Error|die|Busy|failed|O_DIRECT" | tail -25
        systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
        return 1
    fi
    echo "[$(date +%H:%M:%S)] ARM $tag READY on loopback"
    start_samplers "$tag"
    sleep 2

    python3 -u "$D/cold_pf_run.py" --url "$URL" --prompts "$D/pf_prompts32.json" \
        --order "$order" --warmup-idx "$widx" --out "$OUT/${tag}_cold.json" || echo "cold_pf_run rc=$?"

    if [[ "$tag" == "PFC_joint_all" || "$tag" == "M2_r1plainwc" ]]; then
        python3 -u "$D/l1_parity_probes.py" verify --url "$URL" --file "$D/pre_upgrade_L1_token_hashes.json" > "$OUT/${tag}_l1_parity.log" 2>&1 || true
        tail -5 "$OUT/${tag}_l1_parity.log"
    fi
    local cidx=24
    if [[ "$tag" == "PFC_joint_all" ]]; then cidx=26; elif [[ "$tag" == "M2_r1plainwc" ]]; then cidx=27; fi
    python3 -u "$D/conc_one.py" --url "$URL" --prompts "$D/pf_prompts32.json" --prefill-idx "$cidx" --out "$OUT/${tag}_conc.json" || echo "conc_one rc=$?"

    stop_samplers "$tag"
    systemctl --user stop "${ARMUNIT}.service"
    sleep 2
    wait_gone "$tag-post" || true
    journalctl --user --no-pager -o json --since "$t_start" > "$OUT/${tag}_user_journal.jsonl" 2>/dev/null || true
    echo "[$(date +%H:%M:%S)] ARM $tag done: $(wc -l < "$OUT/${tag}_journal.jsonl") unit journal JSON lines saved."
}

run_arm "M2_base_c" "protected" 0 "" "1,2,3,4" 0 1024 0 || true
run_arm "PFC_joint_all" "protected" 0 "loom/sched-20261220/bin-pfc" "6,7,8,9,10,11" 5 1024 0 || true
run_arm "M2_r1plainwc" "protected" 0 "" "14,15,16,17,18,19" 13 1024 1 || true

echo "[$(date +%H:%M:%S)] All arms complete."
