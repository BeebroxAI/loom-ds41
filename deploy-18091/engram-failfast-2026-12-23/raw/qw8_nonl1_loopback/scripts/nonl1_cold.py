#!/usr/bin/env python3
"""Cold 64K prefill TTFT on a chosen model ID (e.g. non-L1 -efficient) via /v1/completions token IDs."""
import argparse
import json
import statistics as st
import time
import urllib.request


def one(url, model, ids):
    body = {
        'model': model,
        'prompt': ids,
        'max_tokens': 2,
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
    err = None
    try:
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
    except Exception as e:
        err = str(e)
    end = time.monotonic() - t0
    pt = usage.get('prompt_tokens') or len(ids)
    cached = ((usage.get('prompt_tokens_details') or {}).get('cached_tokens')) or 0
    return {
        'prompt_tokens': pt,
        'cached_tokens': cached,
        'ttft_s': round(ttft, 4) if ttft is not None else None,
        'wall_s': round(end, 4),
        'prefill_s_server': tf.get('prefill_seconds'),
        'tps_client': round((pt - cached) / ttft, 2) if ttft and ttft > 0 and not cached else None,
        'tps_server': round(pt / tf['prefill_seconds'], 2) if tf.get('prefill_seconds') else None,
        'err': err,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18143')
    ap.add_argument('--model', default='dsv41-1214-loom-ab-efficient')
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--indices', default='8,9,10,11,12,13,14,15')
    ap.add_argument('--warmup-idx', type=int, default=20)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    data = json.load(open(a.prompts))
    prompts = data['prompts'] if isinstance(data, dict) else data
    runs = []
    t0_epoch = time.time()
    w = one(a.url, a.model, prompts[a.warmup_idx])
    runs.append({'kind': 'warmup', 'idx': a.warmup_idx, **w})
    for idx in [int(x) for x in a.indices.split(',') if x.strip()]:
        r = one(a.url, a.model, prompts[idx])
        runs.append({'kind': 'timed', 'idx': idx, **r})
        print(f"idx={idx} ttft={r['ttft_s']}s server_pre={r['prefill_s_server']}s tps={r['tps_client']} cached={r['cached_tokens']} err={r['err']}", flush=True)
    timed = [r for r in runs if r['kind'] == 'timed' and r['ttft_s'] and not r['cached_tokens']]
    summary = {
        'model': a.model,
        'n_ok': len(timed),
        'median_ttft_s': round(st.median(r['ttft_s'] for r in timed), 3) if timed else None,
        'median_tps': round(st.median(r['tps_client'] for r in timed), 1) if timed else None,
        'min_ttft_s': min((r['ttft_s'] for r in timed), default=None),
        'max_ttft_s': max((r['ttft_s'] for r in timed), default=None),
        'median_server_pre_s': round(st.median(r['prefill_s_server'] for r in timed if r['prefill_s_server']), 3) if any(r['prefill_s_server'] for r in timed) else None,
    }
    summary['t0_epoch'] = t0_epoch
    summary['t1_epoch'] = time.time()
    json.dump({'summary': summary, 'runs': runs}, open(a.out, 'w'), indent=2)
    print('COLD_NONL1_SUMMARY', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
