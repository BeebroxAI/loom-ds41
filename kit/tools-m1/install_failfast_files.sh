#!/usr/bin/env bash
# Install ONLY the two failfast binaries from $HOME/loom/sched-20261220/bin-failfast into $ROOT atomically + update B.sha256 binary lines.
set -euo pipefail
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
B=$HOME/loom/sched-20261220/bin-failfast
RB=$HOME/loom/rollback-pre-failfast-20261223

[[ $(sha256sum "$B/tensorfold-native" | cut -d' ' -f1) == 8690671a4ed35e427de7ee9783798d2e5729323242cc7260ce620f4742908fee ]] || { echo "bad staged failfast tensorfold hash" >&2; exit 2; }
[[ $(sha256sum "$B/tf-dsv41-lanes" | cut -d' ' -f1) == 02c580ea0c465d4e6133d6cfd3ba4a2856e4e30e1c90ef59621df46129487872 ]] || { echo "bad staged failfast lanes hash" >&2; exit 2; }
if pgrep -x 'tensorfold-nati' >/dev/null || pgrep -x 'tf-dsv41-lanes' >/dev/null; then
    echo "engine still running on $(hostname -s); refusing install" >&2; exit 4
fi

mkdir -p "$RB"
if [[ ! -e "$RB/tensorfold-native" ]]; then
    cp -p "$R/host/zig-out/native-hip/bin-stock-m2/tensorfold-native" "$RB/tensorfold-native"
    cp -p "$R/host/zig-out/native-hip/bin-stock-m2/tf-dsv41-lanes" "$RB/tf-dsv41-lanes"
    [[ ! -e $R/B.sha256 ]] || cp -p "$R/B.sha256" "$RB/B.sha256"
fi
(cd "$RB" && sha256sum tensorfold-native tf-dsv41-lanes > SHA256SUMS && sha256sum --quiet -c SHA256SUMS)

cp -p "$B/tensorfold-native" "$R/host/zig-out/native-hip/bin/.tensorfold-native.fftmp"
cp -p "$B/tf-dsv41-lanes" "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.fftmp"
chmod 755 "$R/host/zig-out/native-hip/bin/.tensorfold-native.fftmp" "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.fftmp"
mv -f "$R/host/zig-out/native-hip/bin/.tensorfold-native.fftmp" "$R/host/zig-out/native-hip/bin/tensorfold-native"
mv -f "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.fftmp" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"

if [[ -e $R/B.sha256 ]]; then
    cd "$R"
    grep -v -E '  host/zig-out/native-hip/bin/(tensorfold-native|tf-dsv41-lanes)$' B.sha256 > B.sha256.new || true
    sha256sum host/zig-out/native-hip/bin/tensorfold-native host/zig-out/native-hip/bin/tf-dsv41-lanes >> B.sha256.new
    mv -f B.sha256.new B.sha256
    sha256sum --quiet -c B.sha256
fi
sha256sum "$R/host/zig-out/native-hip/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"
