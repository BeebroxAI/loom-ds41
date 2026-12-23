#!/usr/bin/env bash
# Full profiling window on loopback 18143: M1 prod (cold ladder + decode C1/C4 + concurrency),
# M2 prod (same), M2 with Engram AIO + prompt QD=64 (cold ladder). Restores production on EXIT.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
D=$HOME/loom/sched-20261220/m1
ROOT=$HOME/loom/deepseek-v4.1-flash-1214-18091
UNIT=dsv41-1214-loom-ab.service
ARMUNIT=dsv41-prof-arm
URL=http://127.0.0.1:18143

OUT=$D/profwin-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_profwin_dir"
LOG=$OUT/window.log
exec > >(tee -a "$LOG") 2>&1
echo "[$(date +%H:%M:%S)] Profiling window start: $OUT"

PROD_STOPPED=0
STOP4=$OUT/.stop4

cleanup() {
    local rc=$?
    echo "[$(date +%H:%M:%S)] EXIT trap (rc=$rc PROD_STOPPED=$PROD_STOPPED): cleaning up..."
    touch "$STOP4" "$OUT/.stop3" 2>/dev/null || true
    ssh -T -o ConnectTimeout=5 strix3 "touch /tmp/prof_s3.stop" 2>/dev/null || true
    systemctl --user stop "${ARMUNIT}.service" >/dev/null 2>&1 || true
    if [[ $PROD_STOPPED == 1 ]]; then
        # kill any lingering rank processes before production
        pkill -x tf-dsv41-lanes 2>/dev/null || true
        pkill -x tensorfold-nati 2>/dev/null || true
        ssh -T -o ConnectTimeout=5 strix3 "pkill -x tf-dsv41-lanes 2>/dev/null || true; pkill -x tensorfold-nati 2>/dev/null || true" 2>/dev/null || true
        sleep 3
        systemctl --user reset-failed "$UNIT" 2>/dev/null || true
        systemctl --user start "$UNIT"
        for _ in $(seq 150); do
            if curl -fs --max-time 2 http://192.168.88.240:18091/health 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then
                echo "[$(date +%H:%M:%S)] Production restored and healthy on :18091"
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

ready_url() {
    local url=$1 u=$2
    for _ in $(seq 150); do
        if curl -fs --max-time 2 "$url/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        if systemctl --user is-failed --quiet "$u"; then return 1; fi
        sleep 2
    done
    return 1
}

# Offline preflight of pair-prof.sh variables
cp "$D/pair-prof.sh" "$OUT/pair-prof.sh" && chmod 755 "$OUT/pair-prof.sh"
bash -n "$OUT/pair-prof.sh" || exit 9
sed '/^exec /,$d' "$OUT/pair-prof.sh" > "$OUT/.vars.sh"
bash -n "$OUT/pair-prof.sh" || exit 9
grep -q "pf_aio pf_zip_clocks pf_timeline pf_coll_time pf_r1_prof" "$OUT/pair-prof.sh" || { echo "declare list preflight failed"; exit 9; }
chmod 755 "$OUT/pair-prof.sh"
cp "$D/prof_sampler.py" "$D/profile_suite.py" "$OUT/"

smu_clean || { echo "SMU not clean before window — aborting"; exit 3; }
PROD_STOPPED=1
systemctl --user stop "$UNIT"
for _ in $(seq 30); do gone && break; sleep 1; done
gone || { echo "Production did not exit cleanly"; exit 2; }
echo "[$(date +%H:%M:%S)] Production stopped cleanly; starting loopback arms."

start_sampler() {
    local tag=$1
    rm -f "$OUT/.stop_${tag}" "$OUT/s3_${tag}.jsonl" "$OUT/.s3done_${tag}"
    ssh -T -o ConnectTimeout=5 strix3 "rm -f /tmp/prof_s3.stop; nohup python3 /tmp/prof_sampler.py /tmp/prof_s3.jsonl /tmp/prof_s3.stop >/tmp/prof_s3.log 2>&1 &"
    ( python3 "$OUT/prof_sampler.py" "$OUT/s4_${tag}.jsonl" "$OUT/.stop_${tag}" ) &
}

stop_sampler() {
    local tag=$1
    touch "$OUT/.stop_${tag}"
    ssh -T -o ConnectTimeout=5 strix3 "touch /tmp/prof_s3.stop" 2>/dev/null || true
    sleep 1
    scp -q strix3:/tmp/prof_s3.jsonl "$OUT/s3_${tag}.jsonl" 2>/dev/null || true
}

run_arm() {
    local tag=$1 bin_dir=$2 engram_aio=$3 qd=$4 base=$5 full=$6 graphs=${7-1} coll_t=${8-0}
    local t_start=$(date +%s.%N)
    echo "[$(date +%H:%M:%S)] === ARM $tag bin_dir=$bin_dir ENGRAM_AIO=$engram_aio QD=$qd base=$base full=$full ==="
    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    systemctl --user reset-failed "${ARMUNIT}.service" 2>/dev/null || true
    for _ in $(seq 30); do gone && break; sleep 1; done

    local envs=(
        --setenv=TF_DS_BIN_DIR="$bin_dir"
        --setenv=TF_DS_PF_ENGRAM_AIO="$engram_aio"
        --setenv=TF_DS_PROMPT_QD="$qd"
        --setenv=TF_DS_PROMPT_READS=protected
        --setenv=TF_DS_FILL_SLICE_ROWS=1024
        --setenv=TF_DS_ENGRAM_TRACE=1
        --setenv=TF_DS_ENABLE_TINYERC1=1
        --setenv=TF_DS_ENABLE_LOOP_MAX=1
        --setenv=TF_DS_INTERACTIVE=0
        --setenv=TF_DS_STREAMS=4
        --setenv=TF_DS_MAX_TOKENS_CAP=8192
        --setenv=TF_DS_PF_GRAPHS="$graphs"
        --setenv=TF_DS_COLL_TIME="$coll_t"
    )
    if ! systemd-run --user --unit="${ARMUNIT}" --quiet --collect \
        -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0 -p LimitMEMLOCK=infinity \
        --working-directory="$ROOT" "${envs[@]}" \
        "$OUT/pair-prof.sh" --serve-compact; then
        echo "ARM $tag systemd-run failed"
        return 1
    fi
    if ! ready_url "$URL" "${ARMUNIT}.service"; then
        echo "ARM $tag failed readiness!"
        journalctl --user -u "${ARMUNIT}.service" --no-pager -o cat | grep -v -E "Disconnected|disconnect" | tail -25
        systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
        return 1
    fi
    echo "[$(date +%H:%M:%S)] ARM $tag READY"
    start_sampler "$tag"
    sleep 2

    local p_args=(--tag "$tag" --base "$base" --out "$OUT/${tag}_suite.json")
    if [[ $full == 1 ]]; then p_args+=(--full); elif [[ $full == 2 ]]; then p_args+=(--decode-only); fi
    if ! python3 "$OUT/profile_suite.py" "${p_args[@]}"; then
        echo "ARM $tag profile_suite had nonzero exit (continuing to collect logs)"
    fi
    sleep 2
    stop_sampler "$tag"
    local t_end=$(date +%s.%N)

    systemctl --user stop "${ARMUNIT}.service" 2>/dev/null || true
    sleep 3
    for _ in $(seq 30); do gone && break; sleep 1; done
    # snapshot full unit journal from this arm with epoch timestamps
    journalctl --user --no-pager -o short-epoch --since "@$t_start" --until "@$t_end" > "$OUT/${tag}_journal_all.txt" 2>/dev/null || true
    # Also query all recent unit logs by boot time if unit name changed/recycled
    journalctl --user --no-pager -o short-epoch --since "@$t_start" --until "@$t_end" | grep -E "lanes:|zip_clocks|\"tl\"|Engram|round_clock_us|follow_profile|prefill_engram|round_launches|prefill_phases_ms|\"loaded_s\"|coll time" > "$OUT/${tag}_journal_wide.txt" 2>/dev/null || true
    echo "[$(date +%H:%M:%S)] ARM $tag finished ($(wc -l < "$OUT/${tag}_journal_all.txt") total lines, $(wc -l < "$OUT/${tag}_journal_wide.txt") wide lines)"
    cp -f "$D/last_profwin_dir" /dev/null 2>/dev/null || true
}

run_arm "A_m1" "loom/rollback-pre-m2-20261223" 0 0 0 1 1 0 || true
run_arm "B_m2" "loom/sched-20261220/bin-m2" 0 0 16 1 1 0 || true
run_arm "C_m2_aio_qd64" "loom/sched-20261220/bin-m2" 1 64 16 0 1 0 || true
run_arm "D_m2_eager_coll" "loom/sched-20261220/bin-m2" 0 0 0 2 0 1 || true

echo "[$(date +%H:%M:%S)] All arms complete; exiting to restore production."
