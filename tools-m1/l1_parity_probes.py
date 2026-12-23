#!/usr/bin/env python3
"""L1 stock greedy token-hash probes for cross-start parity bridges (M1 §6.1/§7).

capture: run pre-change L1 probes against BASE_URL (checks /health idle before & after each run).
verify:  run the same probe set on candidate L1 and compare token_sha256 to saved baseline.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request

STOCK = 'dsv41-1214-loom-ab'

SHORT_PROMPTS = [
    'Explain in two sentences why the sky is blue.',
    'Write a Python function is_prime(n: int) -> bool using trial division.',
    'Compute 137 * 249 step by step and give the final integer.',
    'List three primary colors as a comma-separated list.',
    'What is the capital of Japan? Answer with one word.',
    'Write a SQL query selecting name from users where age > 30.',
    'Solve for x: 3x + 7 = 28.',
    'Summarize the plot of Romeo and Juliet in one sentence.',
    'Give the next three terms of the sequence 2, 4, 8, 16,',
    'Write a regex matching an email address with domain example.com.',
    'Translate "good morning" into French and German.',
    'Define recursion in one sentence and give one tiny example.',
]

THINK_PROMPTS = [
    'A bat and ball cost $1.10 total and the bat costs $1.00 more than the ball. How much does the ball cost?',
    'How many positive divisors does 360 have? Show reasoning.',
    'If 5 machines make 5 widgets in 5 minutes, how long for 100 machines to make 100 widgets?',
    'Prove briefly that the sum of two even integers is even.',
    'A train goes 60 km/h for 30 minutes then 90 km/h for 20 minutes. Distance travelled?',
]

FILLER = ('The quick brown fox jumps over the lazy dog near the river bank. '
          'Pack my box with five dozen liquor jugs for the expedition. ')


def probe_list():
    probes = []
    for i, p in enumerate(SHORT_PROMPTS):
        probes.append(dict(id=f'short_off_{i:02d}', prompt=p, draft=False, thinking=False, max_tokens=128))
    for i, p in enumerate(THINK_PROMPTS):
        probes.append(dict(id=f'short_think_{i:02d}', prompt=p, draft=False, thinking=True, effort=75, max_tokens=192))
    for i in range(8):
        ctx = (f'Document {i}.\n' + FILLER * 185) + f'\nQuestion for doc {i}: in one sentence what animal jumps?\n'
        probes.append(dict(id=f'ctx4k_off_{i:02d}', prompt=ctx, draft=False, thinking=False, max_tokens=64))
    for i in range(8):
        probes.append(dict(id=f'short_draft_{i:02d}', prompt=SHORT_PROMPTS[i], draft=True, thinking=False, max_tokens=128))
    return probes


def get_health(base):
    with urllib.request.urlopen(base + '/health', timeout=5) as r:
        return json.load(r)


def is_idle(h):
    lv = h.get('live', {})
    return all(lv.get(k, 0) == 0 for k in ('connections', 'waiting', 'prefilling', 'decoding'))


def run_once(base, model, p, timeout=180):
    body = dict(
        model=model,
        messages=[dict(role='user', content=p['prompt'])],
        temperature=0,
        seed=471,
        max_tokens=p['max_tokens'],
        draft=p['draft'],
        return_token_ids=True,
        cache_prompt=False,
        stream=True,
        stream_options=dict(include_usage=True),
    )
    if p['thinking']:
        body['reasoning_effort'] = p.get('effort', 75)
    else:
        body['reasoning_effort'] = 'none'
        body['chat_template_kwargs'] = dict(thinking=False, enable_thinking=False)
    req = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.monotonic()
    parts_r, parts_c, meta = [], [], {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                break
            ev = json.loads(line[5:])
            if 'error' in ev:
                raise RuntimeError(str(ev['error']))
            for ch in ev.get('choices', []):
                d = ch.get('delta', {})
                if d.get('reasoning_content'):
                    parts_r.append(d['reasoning_content'])
                if d.get('content'):
                    parts_c.append(d['content'])
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
            for k in ('tensorfold', 'usage', 'speculative', 'telemetry'):
                if ev.get(k):
                    meta[k] = ev[k]
    dt = time.monotonic() - t0
    tf = meta.get('tensorfold', {})
    ids = tf.get('token_ids')
    usage = meta.get('usage', {})
    if ids is None or usage.get('completion_tokens') != len(ids):
        raise RuntimeError(f'token_ids mismatch or missing: usage={usage.get("completion_tokens")} ids={len(ids) if ids else None}')
    return dict(
        token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        generated=len(ids),
        finish=finish,
        elapsed_s=round(dt, 4),
        enable_thinking=tf.get('enable_thinking'),
        drafts=tf.get('drafts'),
        tf_extra_keys=sorted(tf.keys()),
        profile=tf.get('profile') or (meta.get('telemetry') or {}).get('profile'),
        speculative=meta.get('speculative'),
        answer=''.join(parts_c)[:400],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['capture', 'verify'])
    ap.add_argument('--url', default='http://192.168.88.240:18091')
    ap.add_argument('--file', required=True)
    ap.add_argument('--require-idle', action='store_true')
    args = ap.parse_args()

    if args.mode == 'capture':
        out = dict(created_epoch=time.time(), url=args.url, model=STOCK, probes={})
        # warm-up once so lazy kernels/graphs are hot
        run_once(args.url, STOCK, dict(prompt='Warm up: say hello.', draft=False, thinking=False, max_tokens=16))
        for p in probe_list():
            # two solo runs must agree
            hashes = []
            rec = None
            solo_ok = True
            for attempt in range(2):
                if args.require_idle:
                    t_wait = time.time()
                    while not is_idle(get_health(args.url)):
                        if time.time() - t_wait > 600:
                            raise SystemExit('Server never went idle for ' + p['id'])
                        time.sleep(2)
                pre = get_health(args.url)
                solo_ok = solo_ok and is_idle(pre)
                rec = run_once(args.url, STOCK, p)
                post = get_health(args.url)
                hashes.append(rec['token_sha256'])
            out['probes'][p['id']] = dict(
                prompt=p['prompt'], draft=p['draft'], thinking=p['thinking'],
                max_tokens=p['max_tokens'], token_sha256=rec['token_sha256'],
                runs_agree=(hashes[0] == hashes[1]), solo_idle=solo_ok,
                generated=rec['generated'], finish=rec['finish'], sample_answer=rec['answer'],
            )
            print(f"{p['id']:16s} sha={rec['token_sha256'][:16]} agree={hashes[0]==hashes[1]} solo={solo_ok} gen={rec['generated']}", flush=True)
        json.dump(out, open(args.file, 'w'), indent=2)
        bad = [k for k, v in out['probes'].items() if not v['runs_agree']]
        print(f'Saved {len(out["probes"])} probes to {args.file}; non-agreeing={bad}', flush=True)
        if bad:
            sys.exit(2)
        return

    base = json.load(open(args.file))
    mismatches = []
    checked = 0
    for pid, ref in base['probes'].items():
        p = dict(prompt=ref['prompt'], draft=ref['draft'], thinking=ref['thinking'], max_tokens=ref['max_tokens'])
        r = run_once(args.url, STOCK, p)
        checked += 1
        ok = r['token_sha256'] == ref['token_sha256']
        print(f"{pid:16s} match={ok} sha={r['token_sha256'][:16]} ref={ref['token_sha256'][:16]}", flush=True)
        if not ok:
            mismatches.append(pid)
    print(json.dumps(dict(checked=checked, mismatches=mismatches, verdict='PASS' if not mismatches else 'FAIL')))
    sys.exit(0 if not mismatches else 1)


if __name__ == '__main__':
    main()
