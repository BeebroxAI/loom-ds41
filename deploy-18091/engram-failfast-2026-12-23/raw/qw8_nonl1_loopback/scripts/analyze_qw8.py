#!/usr/bin/env python3
"""Aggregate QW8 non-L1 loopback A/B results for a window directory."""
import gzip
import json
import os
import re
import statistics as st
import sys


def parse_md(path):
    if not os.path.exists(path):
        return None
    for line in open(path):
        if line.startswith('| `dsv41'):
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            return {
                'model': cells[0].strip('`'),
                'solved': cells[1],
                'rate': cells[2],
                'cap_hit': cells[3],
                'wall_per_solved': cells[4],
                'ttft_ms': cells[7],
                'mean_tokens': cells[8],
            }
    return None


def parse_econ_jsonl(path):
    m = {}
    if not os.path.exists(path):
        return m
    for line in open(path):
        try:
            r = json.loads(line)
            if r.get('task_id') is not None and r.get('model'):
                m[(r['model'], r['task_id'])] = r
        except Exception:
            pass
    return m


def compare_econ(a_jsonl, b_jsonl):
    a = parse_econ_jsonl(a_jsonl)
    b = parse_econ_jsonl(b_jsonl)
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    exact = sum(1 for k in keys if a[k].get('token_sha256') == b[k].get('token_sha256'))
    pa = [a[k].get('prefill_s', 0) for k in keys]
    pb = [b[k].get('prefill_s', 0) for k in keys]
    wa = [a[k].get('wall_s', 0) for k in keys]
    wb = [b[k].get('wall_s', 0) for k in keys]
    ta = [a[k].get('completion_tokens', 0) for k in keys]
    tb = [b[k].get('completion_tokens', 0) for k in keys]
    return {
        'common_tasks': len(keys),
        'token_sha_exact': exact,
        'token_sha_exact_pct': round(100.0 * exact / len(keys), 1),
        'mean_prefill_s_a': round(st.mean(pa), 4) if pa else 0,
        'mean_prefill_s_b': round(st.mean(pb), 4) if pb else 0,
        'mean_wall_s_a': round(st.mean(wa), 3),
        'mean_wall_s_b': round(st.mean(wb), 3),
        'mean_toks_a': round(st.mean(ta), 1),
        'mean_toks_b': round(st.mean(tb), 1),
    }


def parse_l1(path):
    if not os.path.exists(path):
        return None
    t = open(path, errors='ignore').read()
    tail = [l for l in t.splitlines() if l.strip()][-3:]
    verdict = 'PASS' if re.search(r'\bPASS\b|33/33', t) and 'FAIL' not in t.upper() else ('FAIL' if 'FAIL' in t.upper() or re.search(r'\b[0-2]\d/33', t) else 'UNKNOWN')
    return {'verdict': verdict, 'tail': tail}


def parse_zc(path_gz, bounds=None):
    if not os.path.exists(path_gz):
        alt = path_gz.replace('.gz', '')
        if os.path.exists(alt):
            path_gz = alt
        else:
            return None
    recs = []
    op = gzip.open if path_gz.endswith('.gz') else open
    with op(path_gz, 'rt', errors='ignore') as f:
        for line in f:
            if 'zip_clocks' not in line or '65536' not in line:
                continue
            try:
                r = json.loads(line)
                msg = r.get('MESSAGE', '')
                at = msg.find('{')
                if at < 0:
                    continue
                j = json.loads(msg[at:])
                ts_us = int(r.get('__REALTIME_TIMESTAMP', 0))
                if bounds and not (bounds[0] * 1e6 <= ts_us <= bounds[1] * 1e6):
                    continue
                if isinstance(j, dict) and 'ms' in j and j.get('rows') == 65536 and j.get('ms', {}).get('attn'):
                    recs.append(j)
            except Exception:
                pass
    # First 65K run is warmup; subsequent ones are the timed runs
    timed = recs[1:9] if (bounds and len(recs) > 8) else recs
    if not timed:
        return None
    keys = ['attn', 'mix_attn', 'moe_prod', 'moe_down', 'moe_whole', 'route', 'eg_rows', 'x_engram']
    out = {k: round(st.median([j['ms'].get(k, 0) for j in timed]) / 1000.0, 3) for k in keys}  # seconds
    out['non_gap_ms'] = round(st.median([sum(v for k, v in j['ms'].items() if k != 'gap') for j in timed]) / 1000.0, 3)
    out['n_64k_summaries'] = len(timed)
    return out


def main():
    d = sys.argv[1]
    d_off = sys.argv[2] if len(sys.argv) > 2 else d
    arms = ['QW_OFF', 'QW_ON_ALL', 'QW_ON_CORE']
    res = {}
    for a in arms:
        src = d_off if a == 'QW_OFF' else d
        cold = None
        if os.path.exists(f'{src}/{a}_cold_eff.json'):
            cold = json.load(open(f'{src}/{a}_cold_eff.json'))['summary']
        needle = None
        if os.path.exists(f'{src}/{a}_needle_eff.json'):
            needle = json.load(open(f'{src}/{a}_needle_eff.json'))['summary']
        res[a] = {
            'l1': parse_l1(f'{src}/{a}_l1_parity.log'),
            'cold_eff': cold,
            'cold_ttfts': [r['ttft_s'] for r in (json.load(open(f'{src}/{a}_cold_eff.json'))['runs'] if os.path.exists(f'{src}/{a}_cold_eff.json') else []) if r['kind'] == 'timed'],
            'needle_eff': needle,
            'econ_eff_md': parse_md(f'{src}/{a}_econ_eff_nonthink.md'),
            'econ_wide_md': parse_md(f'{src}/{a}_econ_wide_nonthink.md'),
            'zc_eff': parse_zc(f'{src}/{a}_user_journal.jsonl.gz', (cold['t0_epoch'] - 2, cold['t1_epoch'] + 3) if cold and 't0_epoch' in cold else None),
        }
    comp = {}
    for a in ['QW_ON_ALL', 'QW_ON_CORE']:
        comp[a] = {
            'eff': compare_econ(f'{d_off}/QW_OFF_econ_eff_nonthink.jsonl', f'{d}/{a}_econ_eff_nonthink.jsonl'),
            'wide': compare_econ(f'{d_off}/QW_OFF_econ_wide_nonthink.jsonl', f'{d}/{a}_econ_wide_nonthink.jsonl'),
            'cold_pair': None,
        }
        if os.path.exists(f'{d_off}/QW_OFF_cold_eff.json') and os.path.exists(f'{d}/{a}_cold_eff.json'):
            r0 = json.load(open(f'{d_off}/QW_OFF_cold_eff.json'))['runs']
            r1 = json.load(open(f'{d}/{a}_cold_eff.json'))['runs']
            m0 = {r['idx']: r for r in r0 if r['kind'] == 'timed'}
            m1 = {r['idx']: r for r in r1 if r['kind'] == 'timed'}
            common = sorted(set(m0) & set(m1))
            pairs = [(k, m0[k]['ttft_s'], m1[k]['ttft_s']) for k in common if m0[k]['ttft_s'] and m1[k]['ttft_s']]
            if pairs:
                ratios = [b / a_ for _, a_, b in pairs if a_ > 0]
                comp[a]['cold_pair'] = {
                    'n_pairs': len(pairs),
                    'mean_ttft_off_s': round(st.mean(p[1] for p in pairs), 3),
                    'mean_ttft_on_s': round(st.mean(p[2] for p in pairs), 3),
                    'median_ratio_on_over_off': round(st.median(ratios), 4),
                    'pairs': pairs,
                }
    out = {'window': d, 'off_window': d_off, 'arms': res, 'comparisons': comp}
    json.dump(out, open(f'{d}/analysis.json', 'w'), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
