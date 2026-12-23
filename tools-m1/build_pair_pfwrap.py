#!/usr/bin/env python3
"""Generate pair-pfwrap.sh from a given pair.sh: adds TF_DS_ZIP_CLOCKS=1 and TF_DS_PROMPT_WDIRECT passthrough."""
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]
s = open(src_path).read()

anchor = '    SERVE_ENV+=(TF_DS_PROMPT_QD="${prompt_qd[$RANK]}")'
assert s.count(anchor) == 1, f'anchor count {s.count(anchor)}'
s = s.replace(anchor, anchor + '\n    SERVE_ENV+=(TF_DS_ZIP_CLOCKS=1 TF_DS_PROMPT_WDIRECT="${wdirect_val-0}")')

old_def = 'prompt_qd=("${TF_DS_PROMPT_QD-0}" "${TF_DS_PROMPT_QD_WORKER-${TF_DS_PROMPT_QD-0}}")'
assert s.count(old_def) == 1
s = s.replace(old_def, old_def + '\nwdirect_val=${TF_DS_PF_WDIRECT_VAL-0}')

lst = 'prompt_reads prompt_qd engram_trace'
assert s.count(lst) == 2, f'declare count {s.count(lst)}'
s = s.replace(lst, 'prompt_reads prompt_qd wdirect_val engram_trace')

open(dst_path, 'w').write(s)
print('wrote', dst_path)
