#!/usr/bin/env bash
set -euo pipefail
B=/tmp/ds41-oneproc-build/ds41-oneproc-runtime
ROCM=$HOME/opt/rocm-10.0
DEPLOY=$HOME/loom/deepseek-v4.1-flash-1214-18091
KIT=$HOME/tfp-1214/deploy/0145d7f1e594/native-hip/share/tensorfold/hip/gfx1151/dsv41

chmod -R u+w /tmp/ds41-oneproc-build 2>/dev/null || true
rm -rf /tmp/ds41-oneproc-build
mkdir -p "$B"/{bin,lib,libexec,share/hip/dsv41,scripts,src}

# Exact promoted fail-fast binaries (do not touch live running files)
cp "$DEPLOY/host/zig-out/native-hip/bin/tensorfold-native" "$B/libexec/"
cp "$DEPLOY/host/zig-out/native-hip/bin/tf-dsv41-lanes" "$B/libexec/"
cp -r --no-preserve=mode,ownership "$KIT/." "$B/share/hip/dsv41/"
chmod -R u+rwX,go+rX "$B/share/hip/dsv41"

# Iterative ldd transitive closure into flat lib/
cp -L "$ROCM/lib/libamdhip64.so.7" "$B/lib/libamdhip64.so.7"
cp -L "$ROCM/lib/libhipblas.so.3" "$B/lib/libhipblas.so.3"
cp -L /usr/lib64/libibverbs.so.1 "$B/lib/libibverbs.so.1"
cp -L /usr/lib64/libmlx5.so.1 "$B/lib/libmlx5.so.1"
cp -L /usr/lib64/libibverbs/libmlx5-rdmav64.so "$B/lib/libmlx5-rdmav64.so"

is_glibc() {
  case "$(basename "$1")" in
    libc.so*|libm.so*|libmvec.so*|libdl.so*|libpthread.so*|librt.so*|libresolv.so*|ld-linux*|linux-vdso*) return 0 ;;
    *) return 1 ;;
  esac
}

SEARCH_DIRS=("$ROCM/lib" "$ROCM/lib/rocm_sysdeps/lib" "$ROCM/lib/llvm/lib" "$ROCM/lib64" /usr/lib64 /lib64)
find_src() {
  local son=$1 d
  for d in "${SEARCH_DIRS[@]}"; do
    if [[ -e "$d/$son" ]]; then printf '%s\n' "$d/$son"; return 0; fi
  done
  return 1
}
for iter in $(seq 1 20); do
  added=0
  while IFS= read -r f; do
    while IFS= read -r line; do
      if [[ $line == *"=> not found"* ]]; then
        son=${line%% => not found*}
        son=${son#"${son%%[![:space:]]*}"}
        if src=$(find_src "$son") && ! is_glibc "$son"; then
          [[ -e "$B/lib/$son" ]] || { cp -L "$src" "$B/lib/$son"; added=1; }
        fi
      elif [[ $line == *" => /"* ]]; then
        path=$(echo "$line" | awk '{print $3}')
        if [[ $path != "$B/lib/"* ]] && ! is_glibc "$path"; then
          bn=$(basename "$path")
          [[ -e "$B/lib/$bn" ]] || { cp -L "$path" "$B/lib/$bn"; added=1; }
        fi
      fi
    done < <(LD_LIBRARY_PATH="$B/lib" ldd "$f" 2>/dev/null || true)
  done < <(find "$B/lib" "$B/libexec" -type f)
  echo "iter $iter: added=$added, files=$(ls $B/lib | wc -l)"
  [[ $added == 0 ]] && break
done

# Ensure all SONAME links exist for every copied library (e.g. libamdhip64.so.7 etc.)
python3 - "$B" <<'PY'
import os, subprocess, sys
B = sys.argv[1]
L = os.path.join(B, "lib")
for fn in sorted(os.listdir(L)):
    p = os.path.join(L, fn)
    if not os.path.isfile(p): continue
    try:
        out = subprocess.check_output(["readelf", "-d", p], stderr=subprocess.DEVNULL).decode()
    except Exception:
        continue
    for line in out.splitlines():
        if "(SONAME)" in line and "[" in line:
            son = line.split("[",1)[1].split("]")[0]
            sp = os.path.join(L, son)
            if son != fn and not os.path.exists(sp):
                os.symlink(fn, sp)
PY

# Verify no non-glibc dependencies remain unresolved or outside lib/
UNRES=$(LD_LIBRARY_PATH="$B/lib" ldd "$B/libexec/tensorfold-native" "$B/libexec/tf-dsv41-lanes" $B/lib/*.so* 2>/dev/null | grep "not found" || true)
if [[ -n "$UNRES" ]]; then echo "UNRESOLVED LIBS:"; echo "$UNRES"; exit 1; fi

du -sh "$B" "$B/lib" "$B/share/hip/dsv41"
ls "$B/lib" | wc -l
