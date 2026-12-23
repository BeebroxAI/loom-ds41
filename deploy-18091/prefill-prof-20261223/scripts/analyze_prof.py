#!/usr/bin/env python3
"""Analyze profiling window artifacts (suite JSONs, epoch journals, samplers) into per-phase tables."""
import glob
import json
import math
import os
import re
import statistics as st
import sys

WIN = sys.argv[1]


def load_jsonl(p):
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 3) if xs else None


# Parse journal lines: epoch float at start of line
journal_re = re.compile(r'^(\d+\.\d+)\s+')


def parse_journal(path):
    rows = []
    for line in open(path, errors='ignore'):
        m = journal_re.match(line)
        if not m:
            continue
        ts = float(m.group(1))
        msg = line[m.end():]
        rec = {'ts': ts, 'msg': msg}
        # JSON payload lines (zip_clocks, tl, round_clock_us, follow_profile, etc.)
        for key in ('zip_clocks', '"tl"', 'round_clock_us', 'follow_profile', 'prefill_phases_ms', 'round_launches', '"loaded_s"'):
            if key in msg and '{' in msg:
                try:
                    j = json.loads(msg[msg.index('{'):])
                    rec['json'] = j
                except Exception:
                    pass
                break
        if 'Engram prompt' in msg and 'us=' in msg:
            d = dict(re.findall(r'(\w+)=([^\s]+)', msg))
            rec['eg'] = d
        if 'coll time' in msg:
            m2 = re.search(r'coll time \([^)]+\): pass ([\d.]+) ms \(all_gather (\d+) ([\d.]+), exchange (\d+) ([\d.]+), prompt_gather (\d+) ([\d.]+)\); rounds (\d+) ([\d.]+) ms \(all_gather (\d+) ([\d.]+), exchange (\d+) ([\d.]+), prompt_gather (\d+) ([\d.]+)\), ([\d.]+) ms a round', msg)
            if m2:
                g = m2.groups()
                rec['coll'] = {
                    'pass_ms': float(g[0]), 'pass_ag_n': int(g[1]), 'pass_ag_ms': float(g[2]), 'pass_ex_n': int(g[3]), 'pass_ex_ms': float(g[4]), 'pass_pg_n': int(g[5]), 'pass_pg_ms': float(g[6]),
                    'rounds_n': int(g[7]), 'round_ms_total': float(g[8]), 'round_ms_a': float(g[15]),
                    'r_ag_n': int(g[9]), 'r_ag_ms': float(g[10]), 'r_ex_n': int(g[11]), 'r_ex_ms': float(g[12]), 'r_pg_n': int(g[13]), 'r_pg_ms': float(g[14]),
                }
        rows.append(rec)
    return rows


def windows_from_timeline(suite_path):
    marks = load_jsonl(suite_path + '.timeline.jsonl')
    suite = json.load(open(suite_path))
    ws = []
    for i, m in enumerate(marks):
        end = marks[i + 1]['t'] if i + 1 < len(marks) else float('inf')
        ws.append((m['mark'], m['t'], end))
    # Also add fine-grained cold per-request windows
    for r in suite.get('prefill', []):
        ws.append((r['name'], r['t_start'], r['t_end'] + 0.4))
    return ws, suite


def in_win(ts, a, b):
    return a <= ts < b


def summarize_sampler(samples, a, b):
    ss = [s for s in samples if a <= s['t'] < b]
    if len(ss) < 2:
        return None
    dts, pw, busy, sclk, temp = [], [], [], [], []
    nv_mb_s, nv_iops, nv_lat_ms = [], [], []
    rx_mb_s, tx_mb_s = [], []
    eng_cpu_cores, eng_io_mb_s, eng_read_sys_s, eng_rchar_mb_s = [], [], [], []
    mem_min = min(s.get('mem_avail_mb', 999) for s in ss)
    for i in range(1, len(ss)):
        dt = ss[i]['t'] - ss[i - 1]['t']
        if dt <= 0 or dt > 2.0:
            continue
        dts.append(dt)
        if ss[i].get('pw_w'):
            pw.append(ss[i]['pw_w'])
        if ss[i].get('gpu_busy') is not None:
            busy.append(ss[i]['gpu_busy'])
        if ss[i].get('sclk_mhz'):
            sclk.append(ss[i]['sclk_mhz'])
        if ss[i].get('temp_c'):
            temp.append(ss[i]['temp_c'])
        if ss[i].get('nvme') and ss[i - 1].get('nvme'):
            d0 = ss[i]['nvme'][0] - ss[i - 1]['nvme'][0]
            d1 = ss[i]['nvme'][1] - ss[i - 1]['nvme'][1]
            d2 = ss[i]['nvme'][2] - ss[i - 1]['nvme'][2]
            nv_iops.append(d0 / dt)
            nv_mb_s.append(d1 / dt / 1e6)
            nv_lat_ms.append(d2 / d0 if d0 > 0 else 0)
        if ss[i].get('rdma_xmit_b') is not None and ss[i - 1].get('rdma_xmit_b') is not None:
            tx_mb_s.append(max(0, ss[i]['rdma_xmit_b'] - ss[i - 1]['rdma_xmit_b']) / dt / 1e6)
            rx_mb_s.append(max(0, ss[i]['rdma_rcv_b'] - ss[i - 1]['rdma_rcv_b']) / dt / 1e6)
        # engine procs sum deltas
        p_cur, p_old = ss[i].get('procs', {}), ss[i - 1].get('procs', {})
        cpu_d = io_d = sys_d = rc_d = 0.0
        matched = False
        for pid in p_cur:
            if pid in p_old:
                matched = True
                cpu_d += p_cur[pid]['cpu_s'] - p_old[pid]['cpu_s']
                io_d += p_cur[pid]['read_bytes'] - p_old[pid]['read_bytes']
                sys_d += p_cur[pid]['syscr'] - p_old[pid]['syscr']
                rc_d += p_cur[pid]['rchar'] - p_old[pid]['rchar']
        if matched:
            eng_cpu_cores.append(cpu_d / dt)
            eng_io_mb_s.append(io_d / dt / 1e6)
            eng_read_sys_s.append(sys_d / dt)
            eng_rchar_mb_s.append(rc_d / dt / 1e6)
    swap_in = (ss[-1]['vm'].get('pswpin', 0) - ss[0]['vm'].get('pswpin', 0))
    swap_out = (ss[-1]['vm'].get('pswpout', 0) - ss[0]['vm'].get('pswpout', 0))
    return {
        'n': len(ss), 'pw_med_w': med(pw), 'pw_max_w': round(max(pw), 1) if pw else None,
        'sclk_med_mhz': med(sclk), 'sclk_p10_mhz': pct(sclk, 0.1),
        'gpu_busy_med': med(busy), 'temp_max_c': round(max(temp), 1) if temp else None,
        'nv_mb_s_med': med(nv_mb_s), 'nv_iops_med': med(nv_iops), 'nv_read_lat_ms_med': med(nv_lat_ms), 'nv_lat_p95_ms': pct(nv_lat_ms, 0.95),
        'eng_io_mb_s_med': med(eng_io_mb_s), 'eng_read_sys_per_s': med(eng_read_sys_s), 'eng_rchar_mb_s': med(eng_rchar_mb_s), 'eng_cpu_cores_med': med(eng_cpu_cores),
        'rdma_xmit_mb_s_med': med(tx_mb_s), 'rdma_rcv_mb_s_med': med(rx_mb_s),
        'mem_avail_min_mb': mem_min, 'swap_in': swap_in, 'swap_out': swap_out,
    }


out_all = {}
tags = sorted(set(os.path.basename(f)[:-len('_suite.json')] for f in glob.glob(os.path.join(WIN, '*_suite.json'))))
print('Found arm suites:', tags)

for tag in tags:
    spath = os.path.join(WIN, f'{tag}_suite.json')
    ws, suite = windows_from_timeline(spath)
    jrows = parse_journal(os.path.join(WIN, f'{tag}_journal_wide.txt'))
    s4 = load_jsonl(os.path.join(WIN, f's4_{tag}.jsonl'))
    s3 = load_jsonl(os.path.join(WIN, f's3_{tag}.jsonl'))

    # Decode phase summaries from marks
    dec_phases = {}
    for name, a, b in ws:
        if not name.startswith(('decode_', 'c2_dspark_solo_start', 'conc_prefill_begin')):
            continue
        jr = [r for r in jrows if in_win(r['ts'], a, b)]
        tls = [r['json'] for r in jr if 'json' in r and r['json'].get('tl') == 'round']
        tls_ms = [x['ms'] for x in tls]
        coll = [r['coll'] for r in jr if 'coll' in r]
        s4s = summarize_sampler(s4, a, b)
        s3s = summarize_sampler(s3, a, b)
        dec_phases[name] = {
            'span_s': round(b - a, 2),
            'n_tl_rounds': len(tls),
            'tl_round_ms_med': med(tls_ms), 'tl_round_ms_p95': pct(tls_ms, 0.95),
            'tl_round_rows_med': med([x['rows'] for x in tls]),
            'coll': ({'round_ms_per_round': med([c['round_ms_a'] for c in coll if c['rounds_n'] > 0]), 'pass_ms_med': med([c['pass_ms'] for c in coll])} if coll else None),
            'hw_rank0': s4s, 'hw_rank1': s3s,
        }

    # Prefill per-request summary with zip_clocks and slice timings and Engram traces
    pf_rows = []
    for r in suite.get('prefill', []):
        a, b = r['t_start'] - 0.05, r['t_end'] + 0.4
        jr = [x for x in jrows if in_win(x['ts'], a, b)]
        zips = [x['json'] for x in jr if 'json' in x and 'zip_clocks' in x['json']]
        slices = [x['json'] for x in jr if 'json' in x and x['json'].get('tl') == 'slice']
        egs = [x['eg'] for x in jr if 'eg' in x]
        pf_rows.append({'name': r['name'], 'size': r.get('size'), 'cached': r['cached_tokens'], 'pre_s': r['prefill_s'], 'ttft_s': r['ttft_s'], 'pre_tps': r['pre_tps_prefill_s'],
                        'zips': zips, 'slices': slices, 'egs': egs})

    # Aggregate zip_clocks per phase by rank across all cold 64K prefill requests of this arm
    def agg_zip(rows64):
        agg = {0: {'rows': 0, 'ms': {}}, 1: {'rows': 0, 'ms': {}}}
        for r in rows64:
            for z in r['zips']:
                rk = z.get('rank')
                if rk not in agg:
                    continue
                agg[rk]['rows'] += z.get('rows', 0)
                for k, v in z.get('ms', {}).items():
                    agg[rk]['ms'][k] = agg[rk]['ms'].get(k, 0) + v
        res = {}
        for rk, d in agg.items():
            if d['rows']:
                tot = sum(d['ms'].values())
                res[f'rank{rk}'] = {'rows': d['rows'], 'sum_ms_per_1024': round(tot / d['rows'] * 1024, 2), 'eff_tps_from_sum': round(d['rows'] / (tot / 1000), 1),
                                     'ms_per_1024_by_phase': {k: round(v / d['rows'] * 1024, 2) for k, v in sorted(d['ms'].items(), key=lambda kv: -kv[1])}}
        return res

    pf64 = [x for x in pf_rows if x['size'] == 65536]
    # Aggregate slices ms and queue_ms per 1024 rows for 64K cold
    sl_ms = [s.get('ms', 0) / max(1, s.get('rows', 1)) * 1024 for r in pf64 for s in r['slices']]
    sl_q = [s.get('queue_ms', 0) / max(1, s.get('rows', 1)) * 1024 for r in pf64 for s in r['slices']]
    sl_why = {}
    for r in pf64:
        for s in r['slices']:
            w = s.get('why', '?')
            sl_why.setdefault(w, []).append(s.get('ms', 0) / max(1, s.get('rows', 1)) * 1024)
    # Engram trace stats for 64K cold
    egs_all = [e for r in pf64 for e in r['egs']]
    eg_us = [int(e['us']) / 1000.0 for e in egs_all if 'us' in e]
    eg_bytes = [int(e['rank_read_bytes']) / 1e6 for e in egs_all if e.get('rank_read_bytes') not in (None, 'null')]
    eg_hits = [int(e['hits']) / max(1, int(e['rows']) - int(e['duplicates'])) * 100 for e in egs_all if 'hits' in e]

    out_all[tag] = {
        'cold_prefill': [
            {'size': r['size'], 'cached': r['cached_tokens'], 'pre_s': round(r['prefill_s'], 3) if r.get('prefill_s') else None, 'pre_tps': r['pre_tps_prefill_s'], 'ttft_tps': r['pre_tps_ttft']}
            for r in suite.get('prefill', [])
        ],
        'zip_64k': agg_zip(pf64),
        'slice_64k_ms_per_1024': {'median_ms': med(sl_ms), 'queue_ms_med': med(sl_q), 'by_why_med': {k: med(v) for k, v in sl_why.items()}},
        'engram_trace_64k': {'calls': len(egs_all), 'us_per_call_med_ms': med(eg_us), 'us_per_call_p90_ms': pct(eg_us, 0.9), 'nand_MB_per_call_med': med(eg_bytes), 'cache_hit_pct_med': med(eg_hits)},
        'decode_suite': suite.get('decode'),
        'c4': ({'agg_tps': suite['c4'].get('agg_tps'), 'wall_s': suite['c4'].get('wall_s'), 'per_stream_tps': [round((x['completion_tokens'] or x['ntok_events']) / x['wall_s'], 1) for x in suite['c4'].get('streams', [])]} if isinstance(suite.get('c4'), dict) else None),
        'conc': suite.get('conc') and {
            'cold_64k_ttft_s': suite['conc'].get('prefill_cold_64k', {}).get('ttft_s'),
            'cold_64k_pre_tps': suite['conc'].get('prefill_cold_64k', {}).get('pre_tps_prefill_s'),
            'windows': suite['conc'].get('windows'),
            'c2_dspark_solo': suite['conc'].get('c2_dspark_solo'),
        },
        'dec_phases': dec_phases,
    }

    # Exit-profile JSON lines (round_clock_us, follow_profile, prefill_engram_ms, loaded_s)
    exit_j = {}
    for r in jrows:
        j = r.get('json') or {}
        for k in ('round_clock_us', 'follow_profile', 'prefill_phases_ms', 'loaded_s'):
            if k in j:
                exit_j.setdefault(f"{k}_rank{j.get('rank')}", j)
        if 'engram_read_ms' in r['msg'] and 'follow_profile' in r['msg']:
            pass
    out_all[tag]['exit_profile_json'] = exit_j
    # raw lines containing follow_profile / round_clock_us (save strings for full detail)
    out_all[tag]['exit_raw_lines'] = [r['msg'][r['msg'].index('{'):] for r in jrows if 'follow_profile' in r['msg'] or 'round_clock_us' in r['msg'] or 'round_launches' in r['msg']]

json.dump(out_all, open(os.path.join(WIN, 'analysis.json'), 'w'), indent=2)

# Print compact digest for immediate reading
for tag, d in out_all.items():
    print(f"\n================ {tag} ================")
    for sz in (2048, 8192, 32768, 65536):
        sub = [r for r in d['cold_prefill'] if r['size'] == sz]
        if sub:
            print(f"  Cold {sz:6d}: med pre_s={med([x['pre_s'] for x in sub])}s med pre_tps={med([x['pre_tps'] for x in sub])} cached_set={sorted(set(x['cached'] for x in sub))}")
    if d['zip_64k']:
        print("  Zip clocks 64K cold (ms per 1024 tokens):", json.dumps(d['zip_64k']))
    print("  Slice 64K:", json.dumps(d['slice_64k_ms_per_1024']))
    print("  Engram trace 64K:", json.dumps(d['engram_trace_64k']))
    for dec in d['decode_suite'] or []:
        print(f"  Decode {dec['name']}: dec_tps={dec['dec_tps']} pre_s={round(dec['prefill_s'],3) if dec['prefill_s'] else None} cached={dec['cached_tokens']} decode_s={round(dec['decode_s'],3) if dec['decode_s'] else None} chunk_itl_p50/p95={dec['itl_p50_ms']}/{dec['itl_p95_ms']}")
    print("  C4:", json.dumps(d['c4']))
    if d['conc']:
        print("  Conc:", json.dumps(d['conc'])[:900])
    for pk, pv in d['dec_phases'].items():
        print(f"  Phase {pk}: rounds={pv['n_tl_rounds']} tl_round_ms={pv['tl_round_ms_med']}/{pv['tl_round_ms_p95']} coll={pv['coll']} hw0={{pw:{pv['hw_rank0']['pw_med_w'] if pv['hw_rank0'] else None}W, sclk:{pv['hw_rank0']['sclk_med_mhz'] if pv['hw_rank0'] else None}MHz, nvMBs:{pv['hw_rank0']['nv_mb_s_med'] if pv['hw_rank0'] else None}, cpu:{pv['hw_rank0']['eng_cpu_cores_med'] if pv['hw_rank0'] else None}}} hw1_nv={pv['hw_rank1']['nv_mb_s_med'] if pv['hw_rank1'] else None}")
    for ln in d['exit_raw_lines']:
        print("  EXIT:", ln[:1500])
