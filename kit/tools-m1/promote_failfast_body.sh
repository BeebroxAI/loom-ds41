#!/usr/bin/env bash
# Promote Engram failfast binaries (commit 75b1c5a) to production :18091 on strix4 + strix3.
# Auto-rolls back to promoted M2 binaries (bin-stock-m2) on any failure.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
D=$HOME/loom/sched-20261220/m1
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles
URL=http://192.168.88.240:18091
OUT=$D/ff-promote-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_ff_promote_dir"

FF_N=8690671a4ed35e427de7ee9783798d2e5729323242cc7260ce620f4742908fee
FF_L=02c580ea0c465d4e6133d6cfd3ba4a2856e4e30e1c90ef59621df46129487872

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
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
clean_nodes() {
    systemctl --user stop "$UNIT" >/dev/null 2>&1 || true
    systemctl --user reset-failed "$UNIT" >/dev/null 2>&1 || true
    for pid in $(pgrep -x 'tensorfold-nati' || true) $(pgrep -x 'tf-dsv41-lanes' || true); do kill -TERM "$pid" 2>/dev/null || true; done
    ssh -T -o BatchMode=yes strix3 'for pid in $(pgrep -x "tensorfold-nati" || true) $(pgrep -x "tf-dsv41-lanes" || true); do kill -TERM "$pid" 2>/dev/null || true; done' || true
    sleep 2
    for pid in $(pgrep -x 'tensorfold-nati' || true) $(pgrep -x 'tf-dsv41-lanes' || true); do kill -KILL "$pid" 2>/dev/null || true; done
    ssh -T -o BatchMode=yes strix3 'for pid in $(pgrep -x "tensorfold-nati" || true) $(pgrep -x "tf-dsv41-lanes" || true); do kill -KILL "$pid" 2>/dev/null || true; done' || true
    gone
}
healthy_now() {
    curl -fs --max-time 2 "$URL/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1
}
start_unit_retry() {
    for attempt in 1 2 3 4; do
        log "Start attempt $attempt/4..."
        clean_nodes || { log "Cleanup failed between attempts"; return 1; }
        systemctl --user reset-failed "$UNIT" >/dev/null 2>&1 || true
        rm -f "$PROF"
        timeout --signal=TERM --kill-after=5 170 systemctl --user start "$UNIT" >/dev/null 2>&1 &
        local tp=$!
        for _ in $(seq 80); do
            if healthy_now; then
                for _ in $(seq 15); do
                    if [[ $(systemctl --user is-active "$UNIT" 2>/dev/null) == active ]]; then
                        wait "$tp" 2>/dev/null || true
                        return 0
                    fi
                    sleep 1
                done
                kill "$tp" 2>/dev/null || true
                return 0
            fi
            local sub
            sub=$(systemctl --user show "$UNIT" -p SubState --value 2>/dev/null || true)
            if [[ "$sub" == "failed" ]]; then
                log "Unit failed in attempt $attempt (SubState=failed); cleaning start-post and retrying"
                break
            fi
            sleep 2
        done
        kill "$tp" 2>/dev/null || true
        clean_nodes || true
        sleep 3
    done
    return 1
}
restore_m2_node() {
    R="$HOME/loom/deepseek-v4.1-flash-1214-18091"
    SB="$HOME/loom/deepseek-v4.1-flash-1214-18091/host/zig-out/native-hip/bin-stock-m2"
    if [[ -f "$SB/tensorfold-native" ]]; then
        cp -p "$SB/tensorfold-native" "$R/host/zig-out/native-hip/bin/.rb-n.tmp"
        cp -p "$SB/tf-dsv41-lanes" "$R/host/zig-out/native-hip/bin/.rb-l.tmp"
        chmod 755 "$R/host/zig-out/native-hip/bin/.rb-n.tmp" "$R/host/zig-out/native-hip/bin/.rb-l.tmp"
        mv -f "$R/host/zig-out/native-hip/bin/.rb-n.tmp" "$R/host/zig-out/native-hip/bin/tensorfold-native"
        mv -f "$R/host/zig-out/native-hip/bin/.rb-l.tmp" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
        if [[ -f "$R/B.sha256" ]]; then
            (cd "$R" && grep -v -E '  host/zig-out/native-hip/bin/(tensorfold-native|tf-dsv41-lanes)$' B.sha256 > B.sha256.new || true)
            (cd "$R" && sha256sum host/zig-out/native-hip/bin/tensorfold-native host/zig-out/native-hip/bin/tf-dsv41-lanes >> B.sha256.new && mv -f B.sha256.new B.sha256)
        fi
        sha256sum "$R/host/zig-out/native-hip/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
    else
        echo "No bin-stock-m2 rollback dir on $(hostname -s)" >&2
        return 1
    fi
}

OK_FLAG=0
on_exit() {
    local rc=$?
    trap - EXIT
    if [[ $OK_FLAG -eq 1 && $rc -eq 0 ]]; then exit 0; fi
    log "!!! Failure (rc=$rc) -> rolling back to M2 binaries on both nodes !!!"
    clean_nodes || true
    restore_m2_node | tee "$OUT/rollback_strix4.log"
    ssh -T -o BatchMode=yes strix3 "$(declare -f restore_m2_node); restore_m2_node" > "$OUT/rollback_strix3.log" 2>&1 || true
    if start_unit_retry; then log "ROLLBACK production READY on M2 binaries"; else log "ROLLBACK production FAILED to become ready"; fi
    exit 1
}
trap on_exit EXIT

[[ $(sha256sum "$HOME/loom/sched-20261220/bin-failfast/tensorfold-native" | cut -d' ' -f1) == "$FF_N" ]] || { log "strix4 staged tensorfold mismatch"; exit 3; }
[[ $(sha256sum "$HOME/loom/sched-20261220/bin-failfast/tf-dsv41-lanes" | cut -d' ' -f1) == "$FF_L" ]] || { log "strix4 staged lanes mismatch"; exit 3; }
ssh -T -o BatchMode=yes strix3 "test \$(sha256sum \$HOME/loom/sched-20261220/bin-failfast/tensorfold-native | cut -d' ' -f1) = $FF_N && test \$(sha256sum \$HOME/loom/sched-20261220/bin-failfast/tf-dsv41-lanes | cut -d' ' -f1) = $FF_L" || { log "strix3 staged hash mismatch"; exit 3; }

clean_nodes || { log "Processes did not exit cleanly"; exit 4; }

log "Installing failfast binaries into canonical $R paths on strix4 and strix3 + updating B.sha256..."
bash "$D/install_failfast_files.sh" > "$OUT/install_strix4.log" 2>&1 || { cat "$OUT/install_strix4.log"; exit 5; }
scp -q "$D/install_failfast_files.sh" strix3:~/loom/sched-20261220/m1/install_failfast_files.sh
ssh -T -o BatchMode=yes strix3 'bash ~/loom/sched-20261220/m1/install_failfast_files.sh' > "$OUT/install_strix3.log" 2>&1 || { cat "$OUT/install_strix3.log"; exit 5; }
cat "$OUT/install_strix4.log" "$OUT/install_strix3.log"

start_unit_retry || { log "Production did not become ready after 4 attempts"; journalctl --user -u "$UNIT" --no-pager -o cat | tail -40; exit 6; }
log "Production /health READY on :18091 (active)."

log "Verifying running process /proc/PID/exe hashes on both nodes..."
: > "$OUT/running_strix4_hashes.txt"
for p in $(pgrep -x 'tensorfold-nati') $(pgrep -x 'tf-dsv41-lanes'); do
    sha256sum "/proc/$p/exe" >> "$OUT/running_strix4_hashes.txt"
done
cat "$OUT/running_strix4_hashes.txt"
ssh -T -o BatchMode=yes strix3 'for p in $(pgrep -x "tensorfold-nati") $(pgrep -x "tf-dsv41-lanes"); do sha256sum /proc/$p/exe; done' | tee "$OUT/running_strix3_hashes.txt"
for hf in "$OUT/running_strix4_hashes.txt" "$OUT/running_strix3_hashes.txt"; do
    BAD=$(awk -v n="$FF_N" -v l="$FF_L" '{ if ($1 != n && $1 != l) c++ } END { print c+0 }' "$hf")
    [[ "$BAD" == "0" && -s "$hf" ]] || { log "Non-failfast or missing running hashes in $hf"; exit 7; }
done

python3 - "$URL" > "$OUT/post_check.log" 2>&1 <<'EOF'
import json, sys, subprocess, time, urllib.request
url = sys.argv[1]
exp_ids = ['dsv41-1214-loom-ab', 'dsv41-1214-loom-ab-efficient', 'dsv41-1214-loom-ab-wide-t1', 'dsv41-1214-loom-ab-max']
with urllib.request.urlopen(url + '/v1/models', timeout=10) as r:
    ids = [x['id'] for x in json.load(r)['data']]
print('model_ids:', ids, flush=True)
assert ids == exp_ids, f'model ids mismatch: {ids}'

expect = {
    exp_ids[0]: ('L1', 'none', 40),
    exp_ids[1]: ('L2', 'tiny-erc3', 40),
    exp_ids[2]: ('L3', 'mixture88-1214-step128-wide-t1', 40),
    exp_ids[3]: ('L4', 'mixture88-1214-step128-t2', 52),
}
for m, (pl, ad, nl) in expect.items():
    body = dict(model=m, messages=[dict(role='user', content='What is 12 * 8? Answer with the number.')],
                temperature=0, max_tokens=128, draft=True, reasoning_effort=75, return_token_ids=True, stream=False)
    req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        o = json.load(r)
    p = ((o.get('speculative') or {}).get('proposer')) or {}
    txt = (o['choices'][0]['message'].get('content') or '')[:120]
    print(m, 'proposer=', {k: p.get(k) for k in ('profile', 'adapter', 'target_layers_per_round')}, 'answer=', repr(txt), flush=True)
    assert p.get('profile') == pl and p.get('adapter') == ad and p.get('target_layers_per_round') == nl, f'profile metadata mismatch on {m}'

D = '/home/cylon_halo4_ai/loom/sched-20261220/m1'
for attempt in (1, 2, 3):
    pr = subprocess.run(['python3', f'{D}/l1_parity_probes.py', 'verify', '--url', url, '--file', f'{D}/pre_upgrade_L1_token_hashes.json'],
                        capture_output=True, text=True, timeout=900)
    print(f'L1 parity attempt {attempt} rc={pr.returncode}', flush=True)
    print('\n'.join(pr.stdout.splitlines()[-4:]), flush=True)
    if pr.returncode == 0:
        break
    time.sleep(8)
assert pr.returncode == 0, 'L1 parity failed after 3 attempts: ' + pr.stdout[-800:]
print('ALL FAILFAST POST-START CHECKS PASS', flush=True)
EOF
RC=$?
cat "$OUT/post_check.log"
[[ $RC -eq 0 ]] || { log "Post-start checks failed (rc=$RC)"; exit 8; }

touch "$OUT/PROMOTED_FAILFAST_OK"
OK_FLAG=1
log "FAILFAST PROMOTED TO PRODUCTION SUCCESSFULLY. Dir: $OUT"
sha256sum "$R/host/zig-out/native-hip/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
