#!/usr/bin/env python3
"""Compact C1 speed / acceptance / round-width snapshot across given model IDs.

Only runs on an endpoint reported idle (for live :18091 pass --require-idle).
Saves raw per-run JSON and prints a compact markdown table.
"""
import argparse
import json
import statistics as st
import time
import urllib.request

PROMPTS = [
    'Explain how a hash table works and mention collision handling in a few short paragraphs.',
    'Write a detailed Python module with docstrings implementing a small LRU cache class and helper functions.',
    'Describe the history and architecture of suspension bridges in clear expository prose.',
]


def get_json(url, path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url.rstrip('/') + path, data=data,
                                 headers={'Content-Type': 'application/json'} if body is not None else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def is_idle(url):
    h = get_json(url, '/health')
    lv = h.get('live', {})
    return all(lv.get(k, 0) == 0 for k in ('connections', 'waiting', 'prefilling', 'decoding'))


def run_one(url, model, prompt, draft, thinking, max_tokens, require_idle=False):
    if require_idle:
        t0 = time.time()
        while not is_idle(url):
            if time.time() - t0 > 180:
                return None
            time.sleep(1.5)
    body = dict(model=model, messages=[dict(role='user', content=prompt)], temperature=0, seed=471,
                max_tokens=max_tokens, draft=draft, return_token_ids=True, cache_prompt=False, stream=False)
    if thinking:
        body['reasoning_effort'] = 75
    else:
        body['reasoning_effort'] = 'none'
        body['chat_template_kwargs'] = dict(thinking=False, enable_thinking=False)
    t0 = time.monotonic()
    obj = get_json(url, '/v1/chat/completions', body)
    dt = time.monotonic() - t0
    tf = obj.get('tensorfold') or {}
    prop = (obj.get('speculative') or {}).get('proposer') or {}
    n = (obj.get('usage') or {}).get('completion_tokens') or len(tf.get('token_ids') or [])
    pre = tf.get('prefill_seconds') or 0.0
    # Decode wall excludes prefill (server prefill_seconds measured in engine)
    dec_wall = max(1e-6, dt - pre)
    rbr = prop.get('rounds_by_rows') or {}
    rounds_n = sum(v[0] for v in rbr.values() if isinstance(v, list) and len(v) >= 2)
    rounds_ms_sum = sum(v[1] for v in rbr.values() if isinstance(v, list) and len(v) >= 2)
    return dict(
        model=model, draft=draft, thinking=thinking, generated=n, wall_s=round(dt, 4), prefill_s=round(pre, 4),
        approx_decode_tps=round((n - 1) / dec_wall, 2) if n > 1 and pre > 0 else None,
        e2e_tps=round(n / dt, 2) if n else None,
        profile=prop.get('profile'), adapter=prop.get('adapter'), layers=prop.get('target_layers_per_round'),
        drafted=prop.get('drafted'), accepted=prop.get('accepted'),
        rounds_from_rows=rounds_n, round_ms_mean=round(rounds_ms_sum / rounds_n, 3) if rounds_n else None,
        rounds_by_rows={k: v[0] for k, v in rbr.items()},
        graphs=prop.get('graphs'),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--require-idle', action='store_true')
    ap.add_argument('--reps', type=int, default=3)
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(',') if m.strip()]
    rows = []
    # warm once per model
    for m in models:
        run_one(args.url, m, 'Warmup: describe the moon briefly.', True, False, 48, args.require_idle)
    for mode_name, draft, thinking, mt in (
        ('native_off', False, False, 160),
        ('dspark_off', True, False, 192),
        ('dspark_think', True, True, 224),
    ):
        for m in models:
            runs = []
            for r in range(args.reps):
                rec = run_one(args.url, m, PROMPTS[r % len(PROMPTS)], draft, thinking, mt, args.require_idle)
                if rec is None:
                    rec = dict(model=m, skipped='not idle')
                    break
                runs.append(rec)
            rows.extend(runs)
            valid = [x for x in runs if 'approx_decode_tps' in x and x.get('approx_decode_tps')]
            if valid:
                med_tps = st.median(x['approx_decode_tps'] for x in valid)
                med_rt = st.median(x['round_ms_mean'] for x in valid if x['round_ms_mean']) if any(x['round_ms_mean'] for x in valid) else None
                accs = [x['accepted'] / x['drafted'] for x in valid if x.get('drafted')]
                print(f"{m:32s} {mode_name:12s} decode~{med_tps:6.2f} tok/s round_ms~{med_rt} layers={valid[0]['layers']} adapter={valid[0]['adapter']} acc={round(st.median(accs),3) if accs else None}", flush=True)
    json.dump(rows, open(args.out, 'w'), indent=2)
    print('Saved', args.out)


if __name__ == '__main__':
    main()
