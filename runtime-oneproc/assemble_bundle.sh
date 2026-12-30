#!/usr/bin/env bash
# Assemble ds41-oneproc-runtime-VERSION.tar.gz. No GPU needed.
#   VERSION=20261230 TAG=1214-18091-prod-encoder-20261230 BIN=DIR KIT=DIR OUT=DIR ./assemble_bundle.sh
# BIN holds tensorfold-native and tf-dsv41-lanes; KIT is the dsv41 HIP kit (manifest.json, objects/).
# TAG must exist in this clone: the engine's licence files come from it.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${VERSION:?}" "${TAG:?}" "${BIN:?}" "${KIT:?}" "${OUT:?}"
ROCM=${ROCM:-$HOME/opt/rocm-10.0}
ZIG=${ZIG:-$HOME/opt/zig/zig}
ARCH=gfx1151
SYS=/usr/lib64
B=$OUT/ds41-oneproc-runtime
[[ ! -e $B ]] || { echo "$B already exists" >&2; exit 1; }
mkdir -p "$B"/{bin,lib,libexec,share/hip/dsv41,scripts,src,licenses,.kpack}

install -m 755 "$BIN/tensorfold-native" "$BIN/tf-dsv41-lanes" "$B/libexec/"
cp -r --no-preserve=mode,ownership "$KIT/." "$B/share/hip/dsv41/"

# The launcher under the rank names, and under the engine names for pair.sh's TF_DS_BIN_DIR.
"$ZIG" cc -target x86_64-linux-musl -static -Os -s -Wall -Werror -o "$B/bin/ds41-rank0" "$here/launcher.c"
for name in ds41-rank1 tensorfold-native tf-dsv41-lanes; do cp "$B/bin/ds41-rank0" "$B/bin/$name"; done

# Libraries: what the engine opens at run time, then everything they need except glibc.
find_lib() {
    local d
    for d in "$ROCM/lib" "$ROCM/lib/rocm_sysdeps/lib" "$ROCM/lib/llvm/lib" "$SYS" "$SYS/libibverbs"; do
        if [[ -e $d/$1 ]]; then echo "$d/$1"; return; fi
    done
    echo "library $1 not found" >&2; return 1
}
queue=(libamdhip64.so.7 libhipblas.so.3 libhsa-amd-aqlprofile64.so libibverbs.so.1 libmlx5.so.1 libmlx5-rdmav64.so)
while (( ${#queue[@]} )); do
    so=${queue[0]}; queue=("${queue[@]:1}")
    case $so in libc.so.*|libm.so.*|libmvec.so.*|libdl.so.*|libpthread.so.*|librt.so.*|libresolv.so.*|ld-linux*) continue ;; esac
    [[ -e $B/lib/$so ]] && continue
    src=$(find_lib "$so")
    install -m 755 "$(readlink -f "$src")" "$B/lib/$so"
    mapfile -t need < <(readelf -d "$B/lib/$so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
    queue+=("${need[@]}")
done

# The BLAS libraries' own GPU kernels: rocBLAS aborts at its first use without them. It looks for them beside
# librocblas.so (rocblas/library) and in ../.kpack.
for lib in rocblas hipblaslt; do
    mkdir -p "$B/lib/$lib/library"
    cp -r --no-preserve=mode,ownership "$ROCM/lib/$lib/library/$ARCH" "$B/lib/$lib/library/"
done
install -m 644 "$ROCM/.kpack/blas_lib_$ARCH.kpack" "$B/.kpack/"

# Licence texts of the redistributed libraries.
for d in amd_comgr hip hipblas hipblaslt origami rocblas rocprofiler-register rocprofiler-sdk-roctx rocr rocroller rocsolver hsa-amd-aqlprofile; do
    for f in "$ROCM/share/doc/$d"/LICENSE*; do install -Dm644 "$f" "$B/licenses/$d/$(basename "$f")"; done
done
install -Dm644 "$ROCM/share/doc/NOTICES.txt" "$B/licenses/rocm/NOTICES.txt"
install -Dm644 "$ROCM/lib/llvm/include/llvm/Support/LICENSE.TXT" "$B/licenses/llvm/LICENSE.TXT"
for d in libgcc libnl3 rdma-core-common; do cp -r --no-preserve=mode,ownership "/usr/share/licenses/$d" "$B/licenses/"; done
mkdir -p "$B/licenses/engine"
git -C "$here/.." archive "$TAG:host" LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES | tar -xf - -C "$B/licenses/engine"
install -m 644 "$here/../LICENSE" "$here/../NOTICE" "$B/"

install -m 755 "$here/ssd-tweaks.sh" "$B/scripts/"
install -m 644 "$here/launcher.c" "$B/src/"
install -m 644 "$here/README.md" "$B/"
hash_of() { sha256sum "$1" | cut -d' ' -f1; }
jq -n --arg name "ds41-oneproc-runtime-$VERSION" --arg tag "$TAG" \
    --arg r0 "$(hash_of "$B/libexec/tensorfold-native")" --arg r1 "$(hash_of "$B/libexec/tf-dsv41-lanes")" \
    --arg kit "$(hash_of "$B/share/hip/dsv41/manifest.json")" \
    --argjson libs "$(find "$B/lib" -maxdepth 1 -type f | wc -l)" \
    '{name: $name, engine_tag: $tag, binaries: {"libexec/tensorfold-native": $r0, "libexec/tf-dsv41-lanes": $r1},
      hip_kit_manifest: $kit, bundled_lib_count: $libs, one_process_per_node: true, tp2_nodes: 2}' > "$B/manifest.json"

chmod -R u+rwX,go+rX,go-w "$B"
(cd "$B" && find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS)
cd "$OUT"
tgz=ds41-oneproc-runtime-$VERSION.tar.gz
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="${VERSION:0:4}-${VERSION:4:2}-${VERSION:6:2} 00:00Z" -cf - ds41-oneproc-runtime | gzip -9n > "$tgz"
sha256sum "$tgz" | tee "$tgz.sha256"
