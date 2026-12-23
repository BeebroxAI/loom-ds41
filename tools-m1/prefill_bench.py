#!/usr/bin/env python3
"""WARNING — CACHE-WARM TAIL BENCHMARK (NOT COLD PREFILL): this script warms ~1K, ~8K, ~32K slices of the SAME
doc32k first, and `cache_prompt` is not honored by this server (prompt cache is unconditional). Later ~8K and ~32K
runs resume from kept cached states, so prompt_tokens / prefill_seconds is inflated (10k-30k tok/s cached tails).
For real cold 64K prefill (verified cached_tokens==0) use `cold_pf_run.py` + `make_pf_prompts.py`."""
import argparse
import json
import statistics as st
import time
import urllib.request


def run_prefill(url, model, text, max_tokens=4, draft=True):
    body = dict(
        model=model,
        messages=[dict(role='user', content=text + '\n\nSummarize in one word.')],
        temperature=0, seed=471, max_tokens=max_tokens, draft=draft,
        return_token_ids=True, cache_prompt=False, stream=True,
        stream_options=dict(include_usage=True),
        reasoning_effort='none', chat_template_kwargs=dict(thinking=False, enable_thinking=False),
    )
    req = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions',
                                 data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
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
            ev = json.loads(p)
            now = time.monotonic()
            for ch in ev.get('choices', []):
                d = ch.get('delta', {})
                if (d.get('content') or d.get('reasoning_content')) and ttft is None:
                    ttft = now - t0
            if ev.get('usage'):
                usage = ev['usage']
            if isinstance(ev.get('tensorfold'), dict) and ev['tensorfold']:
                tf = ev['tensorfold']
    end = time.monotonic() - t0
    pt = usage.get('prompt_tokens', 0)
    pre_s = tf.get('prefill_seconds')
    cached = ((usage.get('prompt_tokens_details') or {}).get('cached_tokens')) or 0
    return dict(
        prompt_tokens=pt, cached_tokens=cached, ttft_s=ttft, total_s=end, prefill_s=pre_s,
        ttft_tps=round(pt / ttft, 1) if ttft else None,
        engine_prefill_tps=round(pt / pre_s, 1) if pre_s else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18143')
    ap.add_argument('--model', default='dsv41-1214-loom-ab')
    ap.add_argument('--doc2k', required=True)
    ap.add_argument('--doc32k', required=True)
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    d2 = open(args.doc2k).read()
    d32 = open(args.doc32k).read()
    # Character slices approximating 1K, 8K, 32K token workloads (token counts read from usage)
    targets = [
        ('~1K', d2[:9500]),
        ('~8K', d32[:40000]),
        ('~32K', d32[:142000]),
    ]
    res = {}
    # Warmup each shape once untimed
    for name, txt in targets:
        run_prefill(args.url, args.model, txt, draft=True)
    for name, txt in targets:
        runs = [run_prefill(args.url, args.model, txt, draft=True) for _ in range(args.reps)]
        tps = [r['ttft_tps'] for r in runs if r['ttft_tps']]
        ttfts = [r['ttft_s'] for r in runs if r['ttft_s']]
        ptoks = [r['prompt_tokens'] for r in runs]
        med_tps = st.median(tps)
        med_ttft = st.median(ttfts)
        res[name] = dict(prompt_tokens=st.median(ptoks), median_ttft_tps=med_tps, median_ttft_s=round(med_ttft, 4),
                         all_ttft_tps=tps, runs=runs)
        print(f"{args.model} {name:5s} prompt_tok~{int(res[name]['prompt_tokens'])} median TTFT prefill {med_tps:.1f} tok/s ({med_ttft:.3f}s) runs_tps={[round(x) for x in tps]}", flush=True)
    json.dump(res, open(args.out, 'w'), indent=2)


if __name__ == '__main__':
    main()
