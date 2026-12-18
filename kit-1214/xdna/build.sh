#!/usr/bin/env bash
# SDK_BIN=/path/to/hrx-loom-0.3.0/bin bash xdna/build.sh /private/build/dir
set -euo pipefail
sdk=$(realpath "${SDK_BIN:-$HOME/loom/.venv/bin}")
src=$(dirname "$(realpath "$0")")
out=${1:?provide an output directory}
mkdir -p "$out"
# The Linux wheel includes the HAL shared library but no C headers. Never link
# the declarations in hal.h to a runtime with a different ABI.
printf '%s  %s\n' 99b699686b7a67dd44e50c1c90b7f0eb4e38cba3d494fec4f5dbcd02a1a72b3c "$sdk/libiree.so" | sha256sum --check --quiet
"$sdk/loom-compile" "$src/score.loom" --root=score --target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11 --format=xdna --output="$out/score.xdna"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror "$src/scorer.c" -L"$sdk" -Wl,-rpath,"$sdk" -liree -o "$out/scorer"
