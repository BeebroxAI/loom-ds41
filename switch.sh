#!/usr/bin/env bash
# Run on Strix4 between jobs. Never stop the other arm just to start a busy one.
set -euo pipefail
[[ $(hostname -s) == strix4 ]] || { echo 'Run on Strix4' >&2; exit 1; }
case "$*" in
    18089) target=18089 previous=18091 ;;
    18091) target=18091 previous=18089 ;;
    *) echo 'Usage: switch.sh 18089|18091' >&2; exit 2 ;;
esac
exec 9>"$XDG_RUNTIME_DIR/loom-1214-switch.lock"
flock -n 9 || { echo 'Another switch is in progress' >&2; exit 1; }
declare -A model=([18089]=dsv41-1214-loom [18091]=dsv41-1214-loom-ab)
ctl=(systemctl --user)
peer=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 strix3)
health() {
    curl -fsS --max-time 4 "http://192.168.88.240:$1/health" |
        jq -e --arg id "${model[$1]}" '.model == $id and .status == "ok" and .warming == false and .context_length == 524270 and .max_batch_size == 4'"$2" >/dev/null
}
stop_idle_arm() {
    local unit=${model[$1]}.service
    "${ctl[@]}" stop "$unit"
    # Both original launchers trap TERM with exit 130. Only acknowledge it
    # after our explicit stop, never for a crash or a failed startup.
    if [[ $("${ctl[@]}" show "$unit" -p ActiveState --value) == failed &&
          $("${ctl[@]}" show "$unit" -p ExecMainStatus --value) == 130 ]]; then
        "${ctl[@]}" reset-failed "$unit"
    fi
}
start() {
    local unit=${model[$1]}.service
    flock -w 60 /var/tmp/halo-gpu.lock true &&
        "${peer[@]}" 'flock -w 60 /var/tmp/halo-gpu.lock true' </dev/null &&
        "${ctl[@]}" start "$unit" && health "$1" ''
}
for port in "$target" "$previous"; do
    unit=${model[$port]}.service
    [[ $("${ctl[@]}" show "$unit" -p LoadState --value) == loaded ]] || { echo "Missing $unit" >&2; exit 1; }
    state=$("${ctl[@]}" show "$unit" -p ActiveState --value)
    case $state in
        active|inactive|failed) ;;
        *) echo "$unit is $state; not switching" >&2; exit 1 ;;
    esac
done
if "${ctl[@]}" is-active -q "${model[$target]}.service"; then
    health "$target" ''
    echo "${model[$target]} already ready on $target"
    exit 0
fi
[[ -z $(ss -H -ltn "sport = :$target") ]] || { echo "Port $target busy" >&2; exit 1; }
restore=0
if "${ctl[@]}" is-active -q "${model[$previous]}.service"; then
    "${peer[@]}" true </dev/null
    for delay in 0 2 2; do
        sleep "$delay"
        health "$previous" ' and (.live | .connections == 0 and .waiting == 0 and .prefilling == 0 and .decoding == 0)' || {
            echo "Port $previous busy or unhealthy; leaving it running" >&2; exit 1;
        }
    done
    stop_idle_arm "$previous"
    restore=1
fi
if ! start "$target"; then
    echo "Failed to start ${model[$target]}" >&2
    "${ctl[@]}" stop "${model[$target]}.service"
    if (( restore )); then
        echo "Restoring ${model[$previous]}" >&2
        start "$previous" || { echo 'Restore failed; inspect both user units' >&2; exit 1; }
    fi
    exit 1
fi
echo "${model[$target]} ready on $target"
