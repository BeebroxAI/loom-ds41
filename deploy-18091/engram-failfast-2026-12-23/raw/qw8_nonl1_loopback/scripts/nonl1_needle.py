#!/usr/bin/env python3
"""Long-context 6-needle retrieval probes on a non-L1 model (tests KV-cache quality from QW8 prefill)."""
import argparse
import json
import random
import re
import urllib.request


def ask(url, model, text, max_tokens=96):
    body = {
        'model': model,
        'prompt': text,
        'max_tokens': max_tokens,
        'temperature': 0,
        'draft': True,
        'stream': False,
    }
    req = urllib.request.Request(
        url.rstrip('/') + '/v1/completions',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d['choices'][0]['text'], ((d.get('usage') or {}).get('prompt_tokens_details') or {}).get('cached_tokens') or 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18143')
    ap.add_argument('--model', default='dsv41-1214-loom-ab-efficient')
    ap.add_argument('--corpus', default='/home/cylon_halo4_ai/loom/sched-20261220/m1/corpus32.txt')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    base = open(a.corpus).read()
    # Repeat base text to reach ~110KB (~28-30K tokens) of realistic prose haystack
    chunk = (base * (115000 // max(len(base), 1) + 1))[:110000]
    rng = random.Random(42)
    probes = []
    for depth in (0.05, 0.22, 0.42, 0.61, 0.78, 0.95):
        code = f"{rng.randint(100000, 999999)}"
        needle = f"\n\n[Archive note {code}: the archival retrieval code for section {depth:.2f} is {code}. Memorize it exactly.]\n\n"
        p = int(len(chunk) * depth)
        text = chunk[:p] + needle + chunk[p:]
        q = text + "\n\nQuestion: List all six 6-digit archival retrieval codes mentioned in the archive notes above, separated by commas, in any order.\nAnswer: "
        out, cached = ask(a.url, a.model, q)
        found = re.findall(r'\b\d{6}\b', out)
        got = sum(1 for c in [code] if c in found)
        # Also do a targeted single-needle probe per position (cleaner measure than one 6-code completion)
        q1 = text + f"\n\nQuestion: What is the archival retrieval code mentioned in the archive notes? Reply with just the 6-digit number.\nAnswer: "
        out1, cached1 = ask(a.url, a.model, q1, max_tokens=24)
        hit1 = 1 if code in out1 else 0
        probes.append({'depth': depth, 'code': code, 'hit_single': hit1, 'out_single': out1.strip()[:120], 'hit_multi': got, 'prompt_tokens_cached': cached1})
        print(f"depth={depth:.2f} code={code} single_hit={hit1} out={out1.strip()[:60]!r} cached={cached1}", flush=True)
    score = sum(p['hit_single'] for p in probes)
    summary = {'model': a.model, 'needles_total': len(probes), 'needles_hit': score}
    json.dump({'summary': summary, 'probes': probes}, open(a.out, 'w'), indent=2)
    print('NEEDLE_SUMMARY', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
