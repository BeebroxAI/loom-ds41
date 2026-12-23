#!/usr/bin/env python3
"""Isolate which concurrency/profile mix triggers a GPU fault, writing results after every scenario."""
import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.request

STOCK = 'dsv41-1214-loom-ab'
L1, L2, L4 = STOCK, STOCK + '-efficient', STOCK + '-max'
L3 = STOCK + '-wide-t1'


def req(url, path, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url.rstrip('/') + path, data=data,
                               headers={'Content-Type': 'application/json'} if body else {})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())


def health_ok(url):
    try:
        st, h = req(url, '/health', None, timeout=5)
        return st == 200 and h.get('status') == 'ok'
    except Exception:
        return False


def one_chat(url, model, prompt, draft, max_tokens=32):
    body = dict(model=model, messages=[dict(role='user', content=prompt)], temperature=0, seed=471,
                max_tokens=max_tokens, draft=draft, cache_prompt=False, stream=False,
                reasoning_effort='none', chat_template_kwargs={'thinking': False, 'enable_thinking': False})
    t0 = time.monotonic()
    st, obj = req(url, '/v1/chat/completions', body, timeout=120)
    dt = time.monotonic() - t0
    n = (obj.get('usage') or {}).get('completion_tokens') or 0
    return st, n, round(dt, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18143')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    _, mj = req(args.url, '/v1/models')
    ids = {x['id'] for x in mj.get('data', [])}
    has_l3 = L3 in ids

    scenarios = [
        ('mix_L1_L2_L4_draft', [L1, L2, L4, L4], True),
        ('solo_L1_x4_draft', [L1] * 4, True),
        ('solo_L4_x4_draft', [L4] * 4, True),
        ('solo_L2_x4_draft', [L2] * 4, True),
        ('native_mix_L1_L2_L4', [L1, L2, L4, L1], False),
    ]
    if has_l3:
        scenarios += [
            ('solo_L3_x4_draft', [L3] * 4, True),
            ('mix_L1_L3_draft', [L1, L3, L1, L3], True),
            ('mix_L3_L4_draft', [L3, L4, L3, L4], True),
            ('mix_L1_L3_native', [L1, L3, L1, L3], False),
            ('mix_all4_draft', [L1, L3, L2, L4], True),
        ]

    report = {'has_l3': has_l3, 'scenarios': [], 'crash_scenario': None}
    for name, models, draft in scenarios:
        s_t0 = time.time()
        rounds_info = []
        err = None
        for r in range(3):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(one_chat, args.url, m, f'Mix {name} round {r} stream {i}: describe trees briefly.', draft)
                        for i, m in enumerate(models)]
                for f in futs:
                    try:
                        f.result()
                    except Exception as exc:
                        err = repr(exc)
            if not health_ok(args.url):
                err = err or 'health endpoint not responding after round'
                break
            rounds_info.append(r)
        entry = dict(name=name, models=[m.replace(STOCK, 'S') for m in models], draft=draft,
                     completed_rounds=len(rounds_info), ok=(err is None and len(rounds_info) == 3),
                     error=err, wall_s=round(time.time() - s_t0, 2))
        report['scenarios'].append(entry)
        if not entry['ok']:
            report['crash_scenario'] = name
        json.dump(report, open(args.out, 'w'), indent=2)
        print(f"scenario {name:24s} ok={entry['ok']} rounds={entry['completed_rounds']}/3 wall={entry['wall_s']}s err={err}", flush=True)
        if not entry['ok']:
            print('STOPPING mix isolation: server unhealthy after ' + name, flush=True)
            break
    print('MIX SUMMARY:', json.dumps([(s['name'], s['ok']) for s in report['scenarios']]), flush=True)


if __name__ == '__main__':
    main()
