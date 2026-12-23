#!/usr/bin/env bash
# Promote staged M1 into production dsv41-1214-loom-ab.service with full automatic rollback on failure.
# Runs on strix4. NEVER SSHes to self; strix3 SSH uses single-quoted remote $HOME or bash -s heredoc.
set -uo pipefail
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
D=$HOME/loom/sched-20261220/m1
OUT=$D/promote-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "$OUT" > "$D/last_promote_dir"
UNIT=dsv41-1214-loom-ab.service
PROF=/run/user/$(id -u)/$UNIT.profiles
URL=http://192.168.88.240:18091
SSH3=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 strix3)

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

gone() {
    for k in $(seq 45); do
        if ! pgrep -x 'tensorfold-nati|tf-dsv41-lanes' >/dev/null && ! "${SSH3[@]}" "pgrep -x 'tensorfold-nati|tf-dsv41-lanes'" >/dev/null; then return 0; fi
        sleep 2
    done
    return 1
}
ready() {
    for k in $(seq 150); do
        if curl -fs --max-time 2 "$URL/health" 2>/dev/null | jq -e '.status == "ok" and .warming == false' >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    return 1
}
smu_clean() {
    local n4 n3
    n4=$(journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l) || n4=0
    n3=$("${SSH3[@]}" "journalctl -k -b -q --no-pager -g 'SMU: No response' 2>/dev/null | wc -l" 2>/dev/null || echo 1)
    log "SMU check: strix4=$n4 strix3=$n3"
    [[ $n4 -eq 0 && $n3 -eq 0 ]]
}

# Pre-flight staging checks BEFORE stopping production
for f in pair.sh adapters.sh econ_eval.py install_m1_files.sh; do
    [[ -f "$R/.m1-stage/$f" ]] || { log "Missing local staged file $R/.m1-stage/$f"; exit 2; }
done
for f in bin/tensorfold-native bin/tf-dsv41-lanes src/dsv41/lora.zig src/server/profiles.zig; do
    [[ -f "$R/.m1-stage/$f" ]] || { log "Missing local staged file $R/.m1-stage/$f"; exit 2; }
done
"${SSH3[@]}" 'bash -s' <<'EOF' || { log "strix3 staged precheck failed"; exit 2; }
set -e
R="$HOME/loom/deepseek-v4.1-flash-1214-18091"
for f in pair.sh adapters.sh econ_eval.py install_m1_files.sh bin/tensorfold-native bin/tf-dsv41-lanes src/dsv41/lora.zig src/server/profiles.zig; do
    test -f "$R/.m1-stage/$f"
done
echo "strix3 staged files all present"
EOF
log "Staged prechecks passed on strix4 and strix3."
smu_clean || { log "Pre-existing SMU fault; abort before touching production"; exit 3; }

[[ -e $PROF ]] && cp -p "$PROF" "$D/profiles.pre-promote"

restore_old_files_local() {
    R="$HOME/loom/deepseek-v4.1-flash-1214-18091"
    RB="$HOME/loom/rollback-pre-tinyerc3-20261223"
    cp -p "$RB/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/.rb-n.tmp"
    cp -p "$RB/bin/tf-dsv41-lanes" "$R/host/zig-out/native-hip/bin/.rb-l.tmp"
    mv -f "$R/host/zig-out/native-hip/bin/.rb-n.tmp" "$R/host/zig-out/native-hip/bin/tensorfold-native"
    mv -f "$R/host/zig-out/native-hip/bin/.rb-l.tmp" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
    cp -p "$RB/pair.sh" "$R/.rb-p.tmp" && mv -f "$R/.rb-p.tmp" "$R/pair.sh"
    [[ ! -e $RB/B.sha256.live ]] || cp -p "$RB/B.sha256.live" "$R/B.sha256"
    chmod 755 "$R/pair.sh"
}

ROLLBACK_STARTED=0
on_exit() {
    rc=$?
    if [[ $rc -ne 0 || ! -e $OUT/PROMOTED_OK ]]; then
        trap - EXIT
        log "!!! ROLLBACK to pre-M1 binaries and scripts !!!"
        ROLLBACK_STARTED=1
        set +e
        systemctl --user stop "$UNIT" 2>/dev/null
        gone
        restore_old_files_local
        "${SSH3[@]}" 'bash -s' <<'EOF'
R="$HOME/loom/deepseek-v4.1-flash-1214-18091"
RB="$HOME/loom/rollback-pre-tinyerc3-20261223"
cp -p "$RB/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/.rb-n.tmp"
cp -p "$RB/bin/tf-dsv41-lanes" "$R/host/zig-out/native-hip/bin/.rb-l.tmp"
mv -f "$R/host/zig-out/native-hip/bin/.rb-n.tmp" "$R/host/zig-out/native-hip/bin/tensorfold-native"
mv -f "$R/host/zig-out/native-hip/bin/.rb-l.tmp" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
cp -p "$RB/pair.sh" "$R/.rb-p.tmp" && mv -f "$R/.rb-p.tmp" "$R/pair.sh"
[[ ! -e $RB/B.sha256.live ]] || cp -p "$RB/B.sha256.live" "$R/B.sha256"
chmod 755 "$R/pair.sh"
sha256sum "$R/host/zig-out/native-hip/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
EOF
        [[ -e $D/profiles.pre-promote ]] && cp -p "$D/profiles.pre-promote" "$PROF"
        systemctl --user start "$UNIT"
        ready && log "ROLLBACK production READY on original binaries" || log "ROLLBACK production FAILED ready"
        exit 1
    fi
}
trap on_exit EXIT

T0=$(date +%s)
log "Stopping production unit for M1 promotion..."
systemctl --user stop "$UNIT"
gone || { log "engines did not stop cleanly; exiting to restore unit"; exit 2; }
log "Both ranks stopped ($(( $(date +%s) - T0 ))s). Installing staged M1 files in parallel..."

bash "$R/.m1-stage/install_m1_files.sh" > "$OUT/install_strix4.log" 2>&1 &
P4=$!
"${SSH3[@]}" 'bash "$HOME/loom/deepseek-v4.1-flash-1214-18091/.m1-stage/install_m1_files.sh"' > "$OUT/install_strix3.log" 2>&1 &
P3=$!
set +e
wait $P4; R4=$?; wait $P3; R3=$?
set -e
cat "$OUT/install_strix4.log" "$OUT/install_strix3.log"
if [[ $R4 -ne 0 || $R3 -ne 0 ]]; then
    log "Install or B.sha256 check failed (r4=$R4 r3=$R3); exiting to trigger rollback"
    exit 4
fi
log "Both nodes installed and B.sha256 verified ($(( $(date +%s) - T0 ))s)."

[[ -e $D/profiles.pre-promote ]] && cp -p "$D/profiles.pre-promote" "$PROF"
log "Starting production unit (single start)..."
systemctl --user start "$UNIT" || { log "systemctl start failed"; exit 5; }
ready || { log "Production did not become ready in timeout"; journalctl --user -u "$UNIT" --no-pager -o cat | tail -30; exit 6; }
T_READY=$(date +%s)
log "Production READY on M1 binaries after $(( T_READY - T0 ))s total from stop. Running post-start checks..."

python3 - "$URL" > "$OUT/post_check.log" 2>&1 <<'EOF'
import json, sys, subprocess, urllib.request
url = sys.argv[1]
exp_ids = ['dsv41-1214-loom-ab', 'dsv41-1214-loom-ab-efficient', 'dsv41-1214-loom-ab-wide-t1', 'dsv41-1214-loom-ab-max']
with urllib.request.urlopen(url + '/v1/models') as r:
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
pr = subprocess.run(['python3', f'{D}/l1_parity_probes.py', 'verify', '--url', url, '--file', f'{D}/pre_upgrade_L1_token_hashes.json'],
                    capture_output=True, text=True, timeout=900)
print('L1 parity rc=', pr.returncode, flush=True)
print('\n'.join(pr.stdout.splitlines()[-8:]), flush=True)
if pr.returncode != 0:
    print('Retrying L1 parity once after 5s (in case concurrent client perturbed batch rounding)...', flush=True)
    import time; time.sleep(5)
    pr = subprocess.run(['python3', f'{D}/l1_parity_probes.py', 'verify', '--url', url, '--file', f'{D}/pre_upgrade_L1_token_hashes.json'],
                        capture_output=True, text=True, timeout=900)
    print('L1 parity retry rc=', pr.returncode, flush=True)
    assert pr.returncode == 0, 'L1 parity failed twice: ' + pr.stdout[-800:]
print('ALL POST-START CHECKS PASS', flush=True)
EOF
RC=$?
cat "$OUT/post_check.log"
if [[ $RC -ne 0 ]]; then
    log "Post-start checks FAILED (rc=$RC); exiting to trigger rollback"
    exit 7
fi

touch "$OUT/PROMOTED_OK"
log "Promotion checks PASSED; watching Strix3 SMU window until 250s from rank start..."

# Watch SMU until ~250s after rank start (T0 was stop time; rank processes started ~25-40s after T0)
while true; do
    NOW=$(date +%s)
    if (( NOW - T0 >= 255 )); then break; fi
    smu_clean || { log "SMU FAULT DURING POST-PROMOTION WATCH — reporting (no auto-reboot)"; echo "SMU_FAULT" > "$OUT/smu_fault"; break; }
    sleep 25
done
smu_clean
curl -fs "$URL/health" | jq -c '{status, warming, model_ids}' > "$OUT/final_health.json"
cat "$OUT/final_health.json"
log "M1 PROMOTION COMPLETE (total elapsed from stop: $(( $(date +%s) - T0 ))s)"
