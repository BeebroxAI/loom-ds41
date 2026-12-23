#!/usr/bin/env bash
# Install ONLY the two M2 binaries from ~/loom/sched-20261220/bin-m2 into $ROOT atomically + update B.sha256 binary lines.
set -euo pipefail
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
B=$HOME/loom/sched-20261220/bin-m2
RB=$HOME/loom/rollback-pre-m2-20261223

[[ $(sha256sum "$B/tensorfold-native" | cut -d' ' -f1) == 8449496b2db96f07ff680a882e69665b37f7410021e5ca0ea3fb6a28301b5078 ]] || { echo "bad staged M2 tensorfold hash" >&2; exit 2; }
[[ $(sha256sum "$B/tf-dsv41-lanes" | cut -d' ' -f1) == e9c53358980738092dd212fad89ed3be06230df29e92a38810c4389dd68d8545 ]] || { echo "bad staged M2 lanes hash" >&2; exit 2; }
if pgrep -x 'tensorfold-nati' >/dev/null || pgrep -x 'tf-dsv41-lanes' >/dev/null; then
    echo "engine still running on $(hostname -s); refusing install" >&2; exit 4
fi

# One-time pre-M2 (M1) backup - never overwrite if rerun
mkdir -p "$RB"
if [[ ! -e "$RB/tensorfold-native" ]]; then
    cp -p "$R/host/zig-out/native-hip/bin/tensorfold-native" "$RB/tensorfold-native"
    cp -p "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes" "$RB/tf-dsv41-lanes"
    [[ ! -e $R/B.sha256 ]] || cp -p "$R/B.sha256" "$RB/B.sha256"
fi
(cd "$RB" && sha256sum tensorfold-native tf-dsv41-lanes > SHA256SUMS && sha256sum --quiet -c SHA256SUMS)

cp -p "$B/tensorfold-native" "$R/host/zig-out/native-hip/bin/.tensorfold-native.m2tmp"
cp -p "$B/tf-dsv41-lanes" "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.m2tmp"
chmod 755 "$R/host/zig-out/native-hip/bin/.tensorfold-native.m2tmp" "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.m2tmp"
mv -f "$R/host/zig-out/native-hip/bin/.tensorfold-native.m2tmp" "$R/host/zig-out/native-hip/bin/tensorfold-native"
mv -f "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.m2tmp" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"

if [[ -e $R/B.sha256 ]]; then
    cd "$R"
    grep -v -E '  host/zig-out/native-hip/bin/(tensorfold-native|tf-dsv41-lanes)$' B.sha256 > B.sha256.new || true
    sha256sum host/zig-out/native-hip/bin/tensorfold-native host/zig-out/native-hip/bin/tf-dsv41-lanes >> B.sha256.new
    mv -f B.sha256.new B.sha256
    sha256sum --quiet -c B.sha256
fi
sha256sum "$R/host/zig-out/native-hip/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
