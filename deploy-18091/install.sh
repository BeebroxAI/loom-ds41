#!/usr/bin/env bash
# install.sh (each rank): the staged sources and binaries into the 18091 tree; the replaced files go to prev-04b63941/.
set -euo pipefail
r=$HOME/loom/deepseek-v4.1-flash-1214-18091; s=$HOME/loom/sched-20261220/stage; p=$HOME/loom/sched-20261220/prev-04b63941
! pgrep -x 'tensorfold-nati|tf-dsv41-lanes' >/dev/null || { echo "$(hostname -s): engine running"; exit 1; }
cd "$s"; mapfile -t fs < <(find . -type f | sed 's|^\./||' | sort)
if [[ ! -d $p ]]; then
    mkdir -p "$p"; cd "$r"
    for f in "${fs[@]}"; do [[ ! -e $f ]] || cp -a --parents "$f" "$p/"; done
    [[ ! -e B.sha256 ]] || cp -a B.sha256 "$p/"
fi
cd "$s"; cp -a --parents "${fs[@]}" "$r/"
cd "$r"
if [[ -e B.sha256 ]]; then
    for f in "${fs[@]}"; do
        [[ $f == host/zig-out/* ]] && continue
        grep -vF "  $f" B.sha256 >B.sha256.new || :
        sha256sum "$f" >>B.sha256.new; mv B.sha256.new B.sha256
    done
    grep -E '  (host/zig/(src|kernels)/|kernels/|pair.sh|Makefile)' B.sha256 | sha256sum --quiet -c -
fi
echo "$(hostname -s) installed: $(cd host/zig-out/native-hip/bin && sha256sum tensorfold-native tf-dsv41-lanes | cut -c1-16 | tr '\n' ' ') prev kept in $p"
