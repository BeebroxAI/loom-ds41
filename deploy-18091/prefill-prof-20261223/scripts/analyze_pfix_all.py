#!/usr/bin/env python3
"""Summarize all prefill fix windows (cold 64K and concurrency) from raw cold.json / suite.json / conc.json."""
import json
import os
import statistics as st
import glob


def summarize_cold_records(recs):
    clean = [r for r in recs if r.get('cached_tokens', 0) < 64 and r.get('prefill_s')]
    tps = [r['prompt_tokens'] / r['prefill_s'] for r in clean]
    secs = [r['prefill_s'] for r in clean]
    if not tps:
        return None
    ts = sorted(tps)
    return dict(n=len(tps), med_tps=round(st.median(tps), 1), mean_tps=round(st.mean(tps), 1), med_s=round(st.median(secs), 3),
                min_tps=round(min(tps)), max_tps=round(max(tps)), tps_list=[round(x) for x in tps], s_list=[round(x, 2) for x in secs])


rows = []
# earlier suite runs (4-run cold 64K from prof2 M2_base)
s3 = json.load(open('/tmp/prof_results/win3/M2_base_suite.json'))
r3 = [{'prompt_tokens': 65536, 'prefill_s': x['prefill_s'], 'cached_tokens': x['cached_tokens']} for x in s3['prefill'] if x['size'] == 65536][:4]
rows.append(('M2_base (prof2, 4 runs)', summarize_cold_records(r3), None))

for label, p in [
    ('M2_base (pfix1, 6 runs)', '/tmp/pfix_results/win2/M2_base_cold.json'),
    ('O_DIRECT only (pfix1 protected)', '/tmp/pfix_results/win2/PFA_wdirect_prot_cold.json'),
    ('O_DIRECT only (pfix1 baseline)', '/tmp/pfix_results/win2/PFA_wdirect_base_cold.json'),
    ('M2_base (pfix2, 5 runs)', '/tmp/pfix_results/win2_real/M2_conc_base_cold.json'),
    ('O_DIRECT+flagwait (pfix2)', '/tmp/pfix_results/win2_real/PFB_wdirect_prot_cold.json'),
    ('Buffered+flagwait (pfix2)', '/tmp/pfix_results/win2_real/PFB_buf_prot_cold.json'),
    ('M2_base (pfc window, 4 runs)', '/tmp/pfix_results/win3_pfc/M2_base_c_cold.json'),
    ('PFC joint-all MoE (pfc window, 6 runs)', '/tmp/pfix_results/win3_pfc/PFC_joint_all_cold.json'),
    ('M2 fillslice0 (pfc window, 2 runs)', '/tmp/pfix_results/win3_pfc/M2_fillslice0_cold.json'),
]:
    if os.path.exists(p):
        d = json.load(open(p))
        rows.append((label, summarize_cold_records(d['runs']), p))

print('=== COLD 64K (prompt_tokens / prefill_s, cached<64) ===')
for label, sm, _ in rows:
    if sm:
        print(f"{label:42s}: med={sm['med_tps']:7.1f} t/s ({sm['med_s']:.2f}s) mean={sm['mean_tps']:7.1f} min={sm['min_tps']} max={sm['max_tps']} n={sm['n']} list={sm['tps_list']}")

print('=== CONCURRENCY (conc_one: 2 decode streams live during cold 64K) ===')
for f in sorted(glob.glob('/tmp/pfix_results/**/*.json', recursive=True)):
    if f.endswith('_conc.json'):
        s = json.load(open(f)).get('summary', {})
        st_ = s.get('decode_streams') or []
        p50 = round(st.median(x['itl_during']['p50'] for x in st_ if x.get('itl_during'))) if st_ else None
        p95 = round(st.median(x['itl_during']['p95'] for x in st_ if x.get('itl_during'))) if st_ else None
        print(f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}: prefill={s.get('conc_prefill_tps')} t/s ({s.get('conc_prefill_s')}s) cached={s.get('conc_cached')} dec ITL during p50={p50}ms p95={p95}ms")

print('=== L1 PARITY LOGS ===')
for f in sorted(glob.glob('/tmp/pfix_results/**/*l1_parity.log', recursive=True)):
    txt = open(f).read()
    verdict = [l for l in txt.splitlines() if 'verdict' in l]
    print(os.path.basename(f), verdict[-1] if verdict else 'no verdict line')
