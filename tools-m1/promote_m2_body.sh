#!/usr/bin/env bash
# Runs on strix4 AFTER clean post-reboot boot, GPU verified healthy.
# Installs M2 binaries on strix4 + strix3, starts production :18091, verifies, auto-rollbacks to pre-M2 (M1) on failure.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
D=$HOME/loom/sched-20261220/m1
RB=$HOME/loom/rollback-pre-m2-20261223
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles
URL=http://192.168.88.240:18091
OUT=$D/m2-promote-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_m2_promote_dir"

M2_N=8449496b2db96f07ff680a882e69665b37f7410021e5ca0ea3fb6a28301b5078
M2_L=e9c53358980738092dd212fad89ed3be06230df29e92a38810c4389dd68d8545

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
ready() {
    for _ in $(seq 150); do
        if curl -fs --max-time 2 "$URL/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    return 1
}
smu_clean_this_boot() {
    local n4 n3
    n4=$(journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l) || n4=0
    n3=$(ssh -T -o BatchMode=yes strix3 "journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l" 2>/dev/null || echo 99)
    log "SMU No response this boot: strix4=$n4 strix3=$n3"
    [[ "$n4" == "0" && "$n3" == "0" ]]
}

restore_m1_node() {
    # Run inside a node (strix4 locally or via ssh strix3)
    R="$HOME/loom/deepseek-v4.1-flash-1214-18091"
    RB="$HOME/loom/rollback-pre-m2-20261223"
    if [[ -f "$RB/tensorfold-native" ]]; then
        cp -p "$RB/tensorfold-native" "$R/host/zig-out/native-hip/bin/.rb-n.tmp"
        cp -p "$RB/tf-dsv41-lanes" "$R/host/zig-out/native-hip/bin/.rb-l.tmp"
        chmod 755 "$R/host/zig-out/native-hip/bin/.rb-n.tmp" "$R/host/zig-out/native-hip/bin/.rb-l.tmp"
        mv -f "$R/host/zig-out/native-hip/bin/.rb-n.tmp" "$R/host/zig-out/native-hip/bin/tensorfold-native"
        mv -f "$R/host/zig-out/native-hip/bin/.rb-l.tmp" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
        [[ ! -f "$RB/B.sha256" ]] || cp -p "$RB/B.sha256" "$R/B.sha256"
        sha256sum "$R/host/zig-out/native-hip/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
    else
        echo "No pre-M2 rollback dir on $(hostname -s)" >&2
        return 1
    fi
}

OK_FLAG=0
on_exit() {
    local rc=$?
    trap - EXIT
    if [[ $OK_FLAG -eq 1 && $rc -eq 0 ]]; then exit 0; fi
    log "!!! Failure (rc=$rc, OK=$OK_FLAG) -> rolling back to pre-M2 (M1) binaries on both nodes !!!"
    systemctl --user stop "$UNIT" >/dev/null 2>&1 || true
    gone || true
    restore_m1_node | tee "$OUT/rollback_strix4.log"
    ssh -T -o BatchMode=yes strix3 'bash -s' < "$D/promote_m2_body.sh.rb_node" > "$OUT/rollback_strix3.log" 2>&1 || true
    [[ -f "$D/profiles.pre-m2prom" ]] && cp -p "$D/profiles.pre-m2prom" "$PROF"
    systemctl --user start "$UNIT" >/dev/null 2>&1 || true
    if ready; then log "ROLLBACK production READY on M1 binaries"; else log "ROLLBACK production FAILED to become ready"; fi
    exit 1
}
trap on_exit EXIT

# Standalone M1 binary restore script for strix3 (executed via ssh bash stdin on rollback)
{ echo 'R="$HOME/loom/deepseek-v4.1-flash-1214-18091"; RB="$HOME/loom/rollback-pre-m2-20261223"';
  echo 'if [ -f "$RB/tensorfold-native" ]; then cp -p "$RB/tensorfold-native" "$R/host/zig-out/native-hip/bin/.rb-n.tmp"; cp -p "$RB/tf-dsv41-lanes" "$R/host/zig-out/native-hip/bin/.rb-l.tmp"; chmod 755 "$R/host/zig-out/native-hip/bin/.rb-n.tmp" "$R/host/zig-out/native-hip/bin/.rb-l.tmp"; mv -f "$R/host/zig-out/native-hip/bin/.rb-n.tmp" "$R/host/zig-out/native-hip/bin/tensorfold-native"; mv -f "$R/host/zig-out/native-hip/bin/.rb-l.tmp" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"; [ ! -f "$RB/B.sha256" ] || cp -p "$RB/B.sha256" "$R/B.sha256"; sha256sum "$R/host/zig-out/native-hip/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"; else echo "no RB on strix3" >&2; exit 1; fi'; } > "$D/promote_m2_body.sh.rb_node"

log "Boot ID: $(cat /proc/sys/kernel/random/boot_id)"
smu_clean_this_boot || { log "SMU not clean this boot — aborting promotion"; exit 3; }
for h in /sys/class/hwmon/hwmon*; do
    if [[ "$(cat "$h/name" 2>/dev/null)" == "amdgpu" ]]; then
        log "strix4 amdgpu hwmon temp1_input=$(cat "$h/temp1_input" 2>/dev/null || echo NA)"
    fi
done

log "Checking staged M2 binaries on both nodes..."
[[ $(sha256sum "$HOME/loom/sched-20261220/bin-m2/tensorfold-native" | cut -d' ' -f1) == "$M2_N" ]] || { log "strix4 bin-m2 tensorfold mismatch"; exit 3; }
[[ $(sha256sum "$HOME/loom/sched-20261220/bin-m2/tf-dsv41-lanes" | cut -d' ' -f1) == "$M2_L" ]] || { log "strix4 bin-m2 lanes mismatch"; exit 3; }
ssh -T -o BatchMode=yes strix3 "test \$(sha256sum \$HOME/loom/sched-20261220/bin-m2/tensorfold-native | cut -d' ' -f1) = $M2_N && test \$(sha256sum \$HOME/loom/sched-20261220/bin-m2/tf-dsv41-lanes | cut -d' ' -f1) = $M2_L" || { log "strix3 bin-m2 hash mismatch"; exit 3; }

[[ -e $PROF ]] && cp -p "$PROF" "$D/profiles.pre-m2prom"
log "Ensuring production stopped..."
systemctl --user stop "$UNIT" 2>/dev/null || true
systemctl --user reset-failed "$UNIT" 2>/dev/null || true
gone || { log "Processes did not exit cleanly"; exit 4; }

log "Installing M2 binaries into $R on strix4 and strix3..."
bash "$D/install_m2_files.sh" > "$OUT/install_strix4.log" 2>&1 || { cat "$OUT/install_strix4.log"; exit 5; }
ssh -T -o BatchMode=yes strix3 'bash ~/loom/sched-20261220/m1/install_m2_files.sh' > "$OUT/install_strix3.log" 2>&1 || { cat "$OUT/install_strix3.log"; exit 5; }
cat "$OUT/install_strix4.log" "$OUT/install_strix3.log"

[[ -e $D/profiles.pre-m2prom ]] && cp -p "$D/profiles.pre-m2prom" "$PROF"
log "Starting production unit $UNIT with M2 binaries..."
systemctl --user start "$UNIT" || { log "systemctl start failed"; journalctl --user -u "$UNIT" --no-pager -o cat | tail -30; exit 6; }
ready || { log "Production did not become ready"; journalctl --user -u "$UNIT" --no-pager -o cat | tail -40; exit 6; }
log "Production /health READY on :18091."

log "Verifying running process /proc/PID/exe hashes on both nodes..."
for node in local strix3; do
    if [[ $node == local ]]; then
        for p in $(pgrep -x 'tensorfold-nati') $(pgrep -x 'tf-dsv41-lanes'); do
            h=$(sha256sum "/proc/$p/exe" 2>/dev/null | cut -d' ' -f1) || continue
            echo "strix4 pid=$p sha=$h"
            [[ "$h" == "$M2_N" || "$h" == "$M2_L" ]] || { log "strix4 running non-M2 binary pid=$p sha=$h"; exit 7; }
        done
    else
        ssh -T -o BatchMode=yes strix3 'for p in $(pgrep -x "tensorfold-nati") $(pgrep -x "tf-dsv41-lanes"); do sha256sum /proc/$p/exe; done' | tee "$OUT/running_strix3_hashes.txt"
        BAD=$(awk -v n="$M2_N" -v l="$M2_L" '{ if ($1 != n && $1 != l) c++ } END { print c+0 }' "$OUT/running_strix3_hashes.txt")
        [[ "$BAD" == "0" && -s "$OUT/running_strix3_hashes.txt" ]] || { log "strix3 running non-M2 or missing hashes"; exit 7; }
    fi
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
print('ALL M2 POST-START CHECKS PASS', flush=True)
EOF
RC=$?
cat "$OUT/post_check.log"
[[ $RC -eq 0 ]] || { log "Post-start checks failed (rc=$RC)"; exit 8; }

smu_clean_this_boot || { log "SMU wedge appeared during M2 start — rolling back"; exit 9; }
touch "$OUT/PROMOTED_M2_OK"
OK_FLAG=1
log "M2 PROMOTED TO PRODUCTION SUCCESSFULLY. Dir: $OUT"
sha256sum "$R/host/zig-out/native-hip/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
