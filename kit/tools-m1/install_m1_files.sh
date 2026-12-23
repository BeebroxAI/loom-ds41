#!/usr/bin/env bash
# Install M1 files from $R/.m1-stage into $R (called ONLY while engines are stopped).
set -euo pipefail
R=$HOME/loom/deepseek-v4.1-flash-1214-18091
S=$R/.m1-stage

# 0. Verify every staged input exists before touching anything
for p in bin/tensorfold-native bin/tf-dsv41-lanes pair.sh adapters.sh econ_eval.py \
         src/dsv41/lora.zig src/dsv41/prompt.zig src/dsv41/round.zig src/dsv41/model.zig src/dsv41/lanes.zig \
         src/server/profiles.zig src/server/stream_preflight_test.zig; do
    [[ -f "$S/$p" ]] || { echo "missing staged input: $S/$p" >&2; exit 3; }
done
# Refuse to overwrite running binaries
if pgrep -x 'tensorfold-nati|tf-dsv41-lanes' >/dev/null; then
    echo "engine still running on $(hostname -s); refusing install" >&2
    exit 4
fi

# 1. Binaries (atomic rename into bin dir)
cp -p "$S/bin/tensorfold-native" "$R/host/zig-out/native-hip/bin/.tensorfold-native.m1tmp"
cp -p "$S/bin/tf-dsv41-lanes" "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.m1tmp"
chmod 755 "$R/host/zig-out/native-hip/bin/.tensorfold-native.m1tmp" "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.m1tmp"
mv -f "$R/host/zig-out/native-hip/bin/.tensorfold-native.m1tmp" "$R/host/zig-out/native-hip/bin/tensorfold-native"
mv -f "$R/host/zig-out/native-hip/bin/.tf-dsv41-lanes.m1tmp" "$R/host/zig-out/native-hip/bin/tf-dsv41-lanes"

# 2. Scripts and evaluator
for f in pair.sh adapters.sh econ_eval.py; do
    cp "$S/$f" "$R/.m1-$f.tmp"
    chmod 755 "$R/.m1-$f.tmp"
    mv -f "$R/.m1-$f.tmp" "$R/$f"
done
chmod 644 "$R/econ_eval.py"

# 3. Zig sources synced to binaries
for f in lora.zig prompt.zig round.zig model.zig lanes.zig; do
    cp "$S/src/dsv41/$f" "$R/host/zig/src/families/dsv41/.$f.m1tmp"
    chmod 644 "$R/host/zig/src/families/dsv41/.$f.m1tmp"
    mv -f "$R/host/zig/src/families/dsv41/.$f.m1tmp" "$R/host/zig/src/families/dsv41/$f"
done
for f in profiles.zig stream_preflight_test.zig; do
    cp "$S/src/server/$f" "$R/host/zig/src/server/.$f.m1tmp"
    chmod 644 "$R/host/zig/src/server/.$f.m1tmp"
    mv -f "$R/host/zig/src/server/.$f.m1tmp" "$R/host/zig/src/server/$f"
done

# 4. Clean B.sha256 regeneration (drop stale build/*.hsaco entries, hash real current files, verify full manifest)
cd "$R"
[[ ! -e B.sha256 ]] || cp -p B.sha256 B.sha256.pre-m1
{
    [[ ! -e B.sha256.pre-m1 ]] || cut -c67- B.sha256.pre-m1
    printf '%s\n' pair.sh adapters.sh econ_eval.py serve-1214.conf \
        host/zig/src/families/dsv41/lora.zig host/zig/src/families/dsv41/prompt.zig \
        host/zig/src/families/dsv41/round.zig host/zig/src/families/dsv41/model.zig \
        host/zig/src/families/dsv41/lanes.zig host/zig/src/families/dsv41/zip_clock.zig \
        host/zig/src/server/profiles.zig host/zig/src/server/stream_preflight_test.zig \
        host/zig-out/native-hip/bin/tensorfold-native host/zig-out/native-hip/bin/tf-dsv41-lanes
} | grep -v -E '^build/' | sort -u | while IFS= read -r p; do [[ -f $p ]] && printf '%s\n' "$p"; done > .m1-bpaths.txt
xargs -d '\n' sha256sum < .m1-bpaths.txt > B.sha256.new
mv -f B.sha256.new B.sha256
sha256sum --quiet -c B.sha256
echo "$(hostname -s): install + B.sha256 check OK"
sha256sum host/zig-out/native-hip/bin/tensorfold-native host/zig-out/native-hip/bin/tf-dsv41-lanes pair.sh serve-1214.conf
