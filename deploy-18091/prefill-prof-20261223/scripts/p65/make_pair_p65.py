#!/usr/bin/env python3
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

old = '    serve_load "$1"\n'
assert s.count(old) == 1
s = s.replace(old, old + '    if [[ -n ${slot_kib_val-} ]]; then COLL_SLOT_KIB=$slot_kib_val; fi\n    if [[ -n ${kit_override-} ]]; then KIT="$kit_override"; fi\n', 1)

old_k = '    local kit=43c0b892b3395ef42eb71b90edceedb289e2a530acb69a4eca4b7ddf51d33f5b\n'
assert s.count(old_k) == 1
s = s.replace(old_k, old_k + '    if [[ -n ${kit_sha-} ]]; then kit="$kit_sha"; fi\n', 1)

old_b = 'bin_dir=${TF_DS_BIN_DIR-}\n'
assert s.count(old_b) == 1
s = s.replace(old_b, old_b + 'slot_kib_val=${TF_DS_SLOT_KIB_VAL-}\nkit_override=${TF_DS_KIT_OVERRIDE-}\nkit_sha=${TF_DS_KIT_SHA-}\n', 1)

assert s.count('bin_dir max_tokens_cap)') == 2
s = s.replace('bin_dir max_tokens_cap)', 'bin_dir max_tokens_cap slot_kib_val kit_override kit_sha)')

# also enable zip_clocks telemetry into SERVE_ENV for phase attribution
old_q = '    SERVE_ENV+=(TF_DS_PROMPT_QD="${prompt_qd[$RANK]}")\n'
assert s.count(old_q) == 1
s = s.replace(old_q, old_q + '    SERVE_ENV+=(TF_DS_ZIP_CLOCKS=1 TF_DS_TIMELINE=1)\n', 1)
open(dst, 'w').write(s)
print('wrote', dst)
