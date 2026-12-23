#!/usr/bin/env python3
"""Generate pair-pf.sh (loopback benchmark pair script) from clean $W/pair.sh via exact string patches.

Changes vs production pair.sh (production $ROOT/pair.sh untouched):
- slice_rows=0 omits TF_DS_FILL_SLICE_ROWS so lanes use full chunk_rows (2048) instead of 1024 mixed_rows
- weight_cache_both=1 enables TF_DS_WEIGHT_CACHE=buffered on rank 0 as well as rank 1
- engram_aio_val sets ENGRAM_AIO (and --aio) for pre-serve_env
- forwards TF_DS_ZIP_CLOCKS and TF_DS_TIMELINE into SERVE_ENV
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

reps = [
    (
        '    if [[ $RANK == 1 ]]; then SERVE_ENV+=(TF_DS_WEIGHT_CACHE=buffered); fi',
        '    if [[ $RANK == 1 || $weight_cache_both == 1 ]]; then SERVE_ENV+=(TF_DS_WEIGHT_CACHE=buffered); fi',
    ),
    (
        '    if [[ $RANK == 0 ]]; then\n        SERVE_ENV+=(TF_DS_FILL_SLICE_ROWS="$slice_rows")',
        '    if [[ $RANK == 0 && $slice_rows != 0 ]]; then\n        SERVE_ENV+=(TF_DS_FILL_SLICE_ROWS="$slice_rows")',
    ),
    (
        '    serve_load "$1"\n',
        '    serve_load "$1"\n    if [[ $pf_slot_kib != 0 ]]; then COLL_SLOT_KIB=$pf_slot_kib; fi\n',
    ),
    (
        '    serve_env\n    SERVE_ENV+=(ROCM_PATH="$rocm"',
        '    ENGRAM_AIO=$engram_aio_val\n    serve_env\n    SERVE_ENV+=(ROCM_PATH="$rocm"',
    ),
    (
        '    SERVE_ENV+=(TF_DS_PROMPT_QD="${prompt_qd[$RANK]}")',
        '    SERVE_ENV+=(TF_DS_PROMPT_QD="${prompt_qd[$RANK]}")\n'
        '    SERVE_ENV+=(TF_DS_ZIP_CLOCKS="$zip_clocks" TF_DS_TIMELINE="$timeline_flag")',
    ),
    (
        'mode=${1:---dry-run}',
        'pf_slot_kib=${TF_DS_PF_SLOT_KIB-0}\n'
        'weight_cache_both=${TF_DS_WEIGHT_CACHE_BOTH-0}\n'
        'engram_aio_val=${TF_DS_PF_ENGRAM_AIO-0}\n'
        'zip_clocks=${TF_DS_ZIP_CLOCKS-1}\n'
        'timeline_flag=${TF_DS_TIMELINE-1}\n'
        'mode=${1:---dry-run}',
    ),
]
for old, new in reps:
    assert s.count(old) == 1, f'expected unique match for: {old!r} (count={s.count(old)})'
    s = s.replace(old, new, 1)

old_dp = 'bin_dir max_tokens_cap)'
new_dp = 'bin_dir max_tokens_cap pf_slot_kib weight_cache_both engram_aio_val zip_clocks timeline_flag)'
assert s.count(old_dp) == 2, f'declare -p lists count={s.count(old_dp)}'
s = s.replace(old_dp, new_dp)

open(dst, 'w').write(s)
print('Wrote', dst)
