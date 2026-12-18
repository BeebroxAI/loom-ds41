#!/usr/bin/env bash
# Add only a temporary test VLAN. Management, default routes and DCB stay untouched.
set -euo pipefail
[[ $(hostname -s) == strix1 ]]
mode=${1:-status}
case $mode in up|down|status) ;; *) echo 'Usage: bash roce-ab.sh up|status|down' >&2; exit 2;; esac
node() {
  set -euo pipefail
  local parent=enp101s0np0 vlan=loom3913 marker=loom-1214-18091-pt-qos address=$2
  [[ $(hostname -s) == "$1" && -e /sys/class/net/$parent ]]
  if [[ -d /sys/class/net/$vlan ]]; then
    [[ $(cat /sys/class/net/$vlan/ifalias) == "$marker" ]] || { echo "Refusing unrelated $vlan"; exit 1; }
    if [[ $3 == down ]]; then sudo ip link delete dev "$vlan"; return; fi
  elif [[ $3 == up ]]; then
    [[ -z $(ip -4 route show exact 10.214.91.0/30) ]]
    sudo -v
    sudo ip link add link "$parent" name "$vlan" type vlan id 3913 egress-qos-map 0:3 3:3
    trap 'sudo ip link delete dev loom3913' ERR
    sudo ip link set dev "$vlan" alias "$marker" mtu 8000
    sudo ip address add "$address/30" dev "$vlan"
    sudo ip link set dev "$vlan" up
    trap - ERR
  else
    echo "$1: test VLAN absent"
    [[ $3 == down ]]; return
  fi
  ip -d -brief address show dev "$vlan"
  ip -4 -o address show dev "$vlan" | grep -Fq " $address/30 "
  local base=/sys/class/infiniband/rocep101s0/ports/1 f i
  for delay in 1 2 3; do
    sleep "$delay"
    for f in "$base"/gid_attrs/ndevs/*; do
      [[ $(cat "$f" 2>/dev/null) == "$vlan" ]] || continue
      i=${f##*/}
      if [[ $(cat "$base/gid_attrs/types/$i") == 'RoCE v2' && $(cat "$base/gids/$i") == *:ffff:0ad6:5b0? ]]; then
        echo "$1 tagged GID $i"; return
      fi
    done
  done
  echo "$1: no RoCE v2 IPv4 GID for $vlan" >&2; exit 1
}
for rank in 3 4; do
  host=strix3-client; [[ $rank == 3 ]] || host=cylon_halo4_ai@192.168.88.240
  remote="$(declare -f node)"$'\n'"node strix$rank 10.214.91.$((rank-2)) $mode"
  ssh -t -o BatchMode=yes -o ConnectTimeout=8 "$host" "bash -c $(printf %q "$remote")"
done
