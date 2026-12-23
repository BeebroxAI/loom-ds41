#!/usr/bin/env python3
"""Run genuinely cold (cached_tokens==0) 64K prefill benchmarks on loopback via /v1/completions token-ID prompts.

For each timed run, verifies usage.prompt_tokens_details.cached_tokens == 0 (allow <64 tolerance; retries once with
a fresh unused prompt if a run hits cache). Saves every run's raw timings and server tensorfold metadata.
"""
import argparse
import json
import statistics as st
import time
import urllib.request


def one(url, ids, max_tokens=2):
    body = {
        'model': 'dsv41-1214-loom-ab',
        'prompt': ids,
        'max_tokens': max_tokens,
        'temperature': 0,
        'draft': True,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    req = urllib.request.Request(
        url.rstrip('/') + '/v1/completions',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.monotonic()
    ttft = None
    usage = {}
    tf = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.strip()
            if not line.startswith(b'data:'):
                continue
            p = line[5:].strip()
            if p == b'[DONE]':
                break
            try:
                ev = json.loads(p)
            except Exception:
                continue
            now = time.monotonic()
            for ch in ev.get('choices', []):
                txt = ch.get('text') or (ch.get('delta') or {}).get('text') or ''
                if txt and ttft is None:
                    ttft = now - t0
            if ev.get('usage'):
                usage = ev['usage']
            if isinstance(ev.get('tensorfold'), dict) and ev['tensorfold']:
                tf = ev['tensorfold']
    end = time.monotonic() - t0
    pt = usage.get('prompt_tokens') or len(ids)
    cached = ((usage.get('prompt_tokens_details') or {}).get('cached_tokens')) or 0
    pre_s = tf.get('prefill_seconds')
    return {
        'prompt_tokens': pt,
        'cached_tokens': cached,
        'ttft_s': ttft,
        'ttft_tps': round(pt / ttft, 1) if ttft else None,
        'total_s': end,
        'prefill_s': pre_s,
        'prefill_tps': round(pt / pre_s, 1) if pre_s else None,
        'widths': tf.get('prefill_widths'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18143')
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--order', default='1,2,3,4', help='comma-separated prompt indices for 4 timed runs')
    ap.add_argument('--warmup-idx', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    data = json.load(open(args.prompts))
    P = data['prompts']
    L = data['length']

    t0 = time.monotonic()
    # tiny warmup + one full 64K warmup on a prompt NOT in timed order
    w_short = one(args.url, P[args.warmup_idx][:2048])
    w_full = one(args.url, P[args.warmup_idx])
    warm_s = time.monotonic() - t0
    print(f'WARMUP done: short pre_s={w_short["prefill_s"]} full 64K ttft={w_full["ttft_s"]:.3f}s pre_s={w_full["prefill_s"]} '
          f'cached={w_full["cached_tokens"]} ttft_tps={w_full["ttft_tps"]}', flush=True)

    runs = []
    order = [int(x) for x in args.order.split(',') if x.strip()]
    # pool of unused prompts for cache-contamination retries
    used = {args.warmup_idx} | set(order)
    pool = [i for i in reversed(range(len(P))) if i not in used]
    for pos, idx in enumerate(order):
        r = one(args.url, P[idx])
        r['requested_idx'] = idx
        r['position'] = pos
        if r['cached_tokens'] >= 64 and pool:
            retry_idx = pool.pop(0)
            print(f'  WARN run {pos} idx={idx} had cached_tokens={r["cached_tokens"]}; retrying with unused idx={retry_idx}', flush=True)
            r = one(args.url, P[retry_idx])
            r['requested_idx'] = retry_idx
            r['position'] = pos
            r['was_retry'] = True
        print(f'  RUN pos={pos} idx={r["requested_idx"]} tok={r["prompt_tokens"]} cached={r["cached_tokens"]} '
              f'ttft={r["ttft_s"]:.3f}s ({r["ttft_tps"]} tok/s) pre_s={r["prefill_s"]} pre_tps={r["prefill_tps"]}', flush=True)
        runs.append(r)

    tts = [r['ttft_s'] for r in runs if r['ttft_s'] is not None and r['cached_tokens'] < 64]
    tps_ttft = [L / t for t in tts]
    pre = [r['prefill_s'] for r in runs if r['prefill_s']]
    pre_tps = [L / p for p in pre]
    summary = {
        'clean_n': len(tts),
        'median_ttft_s': round(st.median(tts), 4) if tts else None,
        'mean_ttft_s': round(st.mean(tts), 4) if tts else None,
        'median_ttft_tps': round(st.median(tps_ttft), 1) if tps_ttft else None,
        'mean_ttft_tps': round(st.mean(tps_ttft), 1) if tps_ttft else None,
        'median_prefill_s': round(st.median(pre), 4) if pre else None,
        'median_prefill_tps': round(st.median(pre_tps), 1) if pre_tps else None,
        'all_ttft_s': [round(t, 3) for t in tts],
        'all_cached': [r['cached_tokens'] for r in runs],
        'warmup_64k_ttft_s': w_full['ttft_s'],
        'warmup_64k_ttft_tps': w_full['ttft_tps'],
    }
    json.dump({'summary': summary, 'runs': runs, 'warmup_full': w_full}, open(args.out, 'w'), indent=2)
    print('SUMMARY ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
