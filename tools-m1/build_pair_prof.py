#!/usr/bin/env python3
"""Generate pair-prof.sh from $W/pair.sh for loopback profiling."""
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

old_env = '    serve_cmd\n'
assert s.count(old_env) == 1
new_env = (
    '    serve_cmd\n'
    '    SERVE_ENV+=(TF_DS_ZIP_CLOCKS="$pf_zip_clocks" TF_DS_TIMELINE="$pf_timeline" TF_DS_ENGRAM_TRACE_RANK="$RANK")\n'
    '    if [[ $pf_coll_time != 0 ]]; then SERVE_ENV+=(TF_DS_COLL_TIME="$pf_coll_time"); fi\n'
    '    if [[ $RANK == 1 && $pf_r1_prof == 1 ]]; then SERVE_CMD+=(--profile 1); fi\n'
)
s = s.replace(old_env, new_env, 1)

old_sl = '    serve_load "$1"\n'
assert s.count(old_sl) == 1
s = s.replace(old_sl, '    ENGRAM_AIO=$pf_aio\n    serve_load "$1"\n    GRAPHS=$pf_graphs\n', 1)

m = re.findall(r'engram_trace [^;]+? max_tokens_cap', s)
assert m
for u in set(m):
    s = s.replace(u, u + ' pf_aio pf_zip_clocks pf_timeline pf_coll_time pf_r1_prof pf_graphs')

old_v = 'engram_trace=${TF_DS_ENGRAM_TRACE-0}\n'
assert s.count(old_v) == 1
s = s.replace(old_v, old_v +
              'pf_aio=${TF_DS_PF_ENGRAM_AIO-0}\n'
              'pf_graphs=${TF_DS_PF_GRAPHS-1}\n'
              'pf_zip_clocks=${TF_DS_ZIP_CLOCKS-1}\n'
              'pf_timeline=${TF_DS_TIMELINE-1}\n'
              'pf_coll_time=${TF_DS_COLL_TIME-0}\n'
              'pf_r1_prof=${TF_DS_R1_PROFILE-1}\n', 1)

open(dst, 'w').write(s)
print('Wrote', dst)
