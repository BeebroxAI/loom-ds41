#!/usr/bin/env python3
"""Concurrency test: 2 decoding streams running while 1 cold 64K prompt prefills.
Outputs exact SSE chunk timestamps -> decode throughput and ITL during prefill window vs solo pre-decode window,
plus prefill_s and TTFT tps of the 64K prompt (cached_tokens reported)."""
import argparse
import json
import statistics as st
import threading
import time
import urllib.request


def stream_req(url, body, out, timeout=300):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + '/v1/completions', data=data, headers={'Content-Type': 'application/json'})
    t0 = time.time()
    ttft = None
    times = []
    last = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            s = raw.decode('utf-8', 'replace').strip()
            if not s.startswith('data:'):
                continue
            p = s[5:].strip()
            if p == '[DONE]':
                break
            ev = json.loads(p)
            last = ev
            txt = ''.join(ch.get('text') or '' for ch in ev.get('choices', []))
            now = time.time()
            if txt and ttft is None:
                ttft = now - t0
            if txt:
                times.append(now)
    t_end = time.time()
    u = last.get('usage') or {}
    tinfo = last.get('tensorfold') or {}
    out.update(
        t_start=t0, t_end=t_end, ttft_s=ttft, wall_s=t_end - t0,
        completion_tokens=u.get('completion_tokens'), prompt_tokens=u.get('prompt_tokens'),
        cached_tokens=u.get('prompt_tokens_details', {}).get('cached_tokens') if isinstance(u.get('prompt_tokens_details'), dict) else 0,
        prefill_s=tinfo.get('prefill_seconds'), decode_s=tinfo.get('decode_seconds'),
        times=times,
    )


def itl_stats(ts, a, b):
    sel = [t for t in ts if a - 0.5 <= t <= b + 0.5]
    its = [(y - x) * 1000 for x, y in zip(sel, sel[1:]) if x >= a - 0.1 and y <= b + 0.1]
    if not its:
        return {}
    its.sort()
    p = lambda q: round(its[min(len(its) - 1, int(len(its) * q))], 1)
    return dict(n=len(its), p50=p(0.5), p95=p(0.95), p99=p(0.99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18143')
    ap.add_argument('--model', default='dsv41-1214-loom-ab')
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--prefill-idx', type=int, default=28)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    P = json.load(open(args.prompts))['prompts']
    results = {'streams': [None, None], 'prefill': None}

    def run_dec(i, ids):
        o = {}
        stream_req(args.url, {'model': args.model, 'prompt': ids, 'max_tokens': 900, 'temperature': 0, 'stream': True}, o)
        results['streams'][i] = o

    t_dec = [threading.Thread(target=run_dec, args=(0, P[22][:2048])), threading.Thread(target=run_dec, args=(1, P[23][:2048]))]
    for t in t_dec:
        t.start()
    time.sleep(4.0)
    pre_o = {}
    stream_req(args.url, {'model': args.model, 'prompt': P[args.prefill_idx], 'max_tokens': 4, 'temperature': 0, 'stream': True}, pre_o)
    results['prefill'] = pre_o
    for t in t_dec:
        t.join(timeout=60)

    a, b = pre_o['t_first'] if 't_first' in pre_o else (pre_o['t_start'] + (pre_o['ttft_s'] or 0)), pre_o['t_end']
    a, b = pre_o['t_start'], pre_o['t_end']
    streams = []
    for o in results['streams']:
        if not o:
            continue
        ts = o['times']
        pre_n = sum(1 for t in ts if t < a)
        dur_n = sum(1 for t in ts if a <= t <= b)
        post_n = sum(1 for t in ts if t > b)
        pre_span = (a - ts[0]) if ts and ts[0] < a else 1
        streams.append(dict(
            pre_tps=round(pre_n / max(pre_span, 0.1), 1),
            during_tps=round(dur_n / max(b - a, 0.1), 1),
            overall_dec_tps=round((o['completion_tokens'] or 0) / max((o.get('decode_s') or o['wall_s']), 0.01), 1),
            itl_pre=itl_stats(ts, ts[0], a - 0.2) if ts else {},
            itl_during=itl_stats(ts, a, b),
        ))
    summary = dict(
        conc_prefill_s=round(pre_o.get('prefill_s') or 0, 3),
        conc_ttft_s=round(pre_o.get('ttft_s') or 0, 3),
        conc_cached=pre_o.get('cached_tokens'),
        conc_prefill_tps=round(65536 / pre_o['prefill_s'], 1) if pre_o.get('prefill_s') else None,
        decode_streams=streams,
    )
    results['summary'] = summary
    json.dump(results, open(args.out, 'w'), indent=2)
    print('CONC_SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
