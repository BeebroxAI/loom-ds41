#!/usr/bin/env bash
# cand-run.sh start "K=V ..." | stop: on Strix4. start stops the 18091 service and serves the candidate build on the
# same port as a transient unit (dsv41-cand); stop ends it and starts the service again with its adapter selection.
set -uo pipefail
export XDG_RUNTIME_DIR=/run/user/$(id -u)
d=$HOME/loom/sched-20261220; unit=dsv41-1214-loom-ab.service; prof=$XDG_RUNTIME_DIR/$unit.profiles
say() { echo "$(date +%T) $*"; }
gone() {
    local k
    for k in $(seq 60); do
        if ! pgrep -x 'tensorfold-nati|tf-dsv41-lanes' >/dev/null && ! ssh -o BatchMode=yes strix3 "pgrep -x 'tensorfold-nati|tf-dsv41-lanes'" >/dev/null; then return 0; fi
        sleep 2
    done
    return 1
}
ready() {
    local k
    for k in $(seq 150); do
        if curl -fs --max-time 2 http://192.168.88.240:18091/health | jq -e '.status == "ok" and .warming == false' >/dev/null; then return 0; fi
        systemctl --user is-active --quiet "$1" || return 1
        sleep 2
    done
    return 1
}
case ${1:-} in
start)
    [[ -e $prof ]] && cp -p "$prof" "$d/profiles.saved"
    [[ -e $d/profiles.saved ]] || { say 'no adapter selection saved'; exit 1; }
    (cd "$d/bin" && sha256sum tensorfold-native tf-dsv41-lanes | cut -c1-16 | tr '\n' ' '); echo
    systemctl --user stop dsv41-cand.service 2>/dev/null
    systemctl --user stop "$unit"; say "service stop rc=$?"
    gone || { say 'engines did not stop'; exit 1; }
    set -a; . "$d/profiles.saved"; set +a
    systemd-run --user --quiet --unit=dsv41-cand --collect -p KillMode=mixed -p TimeoutStopSec=55 -p MemoryMax=111G -p MemorySwapMax=0 \
        --working-directory="$HOME/loom/deepseek-v4.1-flash-1214-18091" \
        --setenv=TF_DS_DSPARK=1 --setenv=TF_DS_INTERACTIVE=1 --setenv=TF_DS_STREAMS=4 \
        --setenv=TF_DS_ENABLE_TINYERC1="$TF_DS_ENABLE_TINYERC1" --setenv=TF_DS_ENABLE_LOOP_MAX="$TF_DS_ENABLE_LOOP_MAX" \
        --setenv=CAND_ENV="${2-}" "$d/cand.sh" --serve-compact || { say 'candidate did not start'; exit 1; }
    if ready dsv41-cand.service; then say "candidate ready: ${2-}"; else say 'candidate not ready'; journalctl --user -u dsv41-cand --no-pager -o cat | tail -25 | cut -c1-300; exit 1; fi ;;
stop)
    systemctl --user stop dsv41-cand.service; say "candidate stop rc=$?"
    gone || say 'engines still present before restart'
    cp -p "$d/profiles.saved" "$prof"
    systemctl --user start "$unit"; say "service start rc=$?"
    curl -fs --max-time 3 http://192.168.88.240:18091/health | jq -c '{status,model,warming}' ;;
*) echo 'cand-run.sh start "K=V ..." | stop' >&2; exit 2 ;;
esac
