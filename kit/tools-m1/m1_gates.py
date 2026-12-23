#!/usr/bin/env python3
"""M1 functional correctness and graph-capture gates (plan §7) for loopback candidate.

Run on strix4: python3 m1_gates.py --url http://127.0.0.1:18143 --pre-l1 pre_upgrade_L1_token_hashes.json --out gates_result.json
"""
import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

STOCK = 'dsv41-1214-loom-ab'
MODELS = {
    'L1': (STOCK, 'none', 40),
    'L2': (STOCK + '-efficient', 'tiny-erc3', 40),
    'L3': (STOCK + '-wide-t1', 'mixture88-1214-step128-wide-t1', 40),
    'L4': (STOCK + '-max', 'mixture88-1214-step128-t2', 52),
}

PARITY_PROMPTS = [
    'Write a Python function fib(n) that returns the n-th Fibonacci number iteratively.',
    'What is 17 * 23 + 19? Explain briefly.',
    'List four planets in order from the Sun.',
    'Write a one-line bash command that counts lines in a file.',
]


def http_json(url, path, body=None, timeout=300, expect_status=200):
    data = json.dumps(body).encode() if body is not None else None
    headers = {'Content-Type': 'application/json'} if body is not None else {}
    req = urllib.request.Request(url.rstrip('/') + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode('utf-8', 'replace')
            try:
                obj = json.loads(raw)
            except Exception:
                obj = {'raw': raw[:500]}
            return r.status, obj
    except urllib.error.HTTPError as e:
        raw = e.read().decode('utf-8', 'replace')[:600]
        try:
            obj = json.loads(raw)
        except Exception:
            obj = {'error': raw}
        return e.code, obj


def chat(url, model, prompt, max_tokens=64, draft=True, thinking=False, extra=None, timeout=300):
    body = dict(
        model=model,
        messages=[dict(role='user', content=prompt)],
        temperature=0,
        seed=471,
        max_tokens=max_tokens,
        draft=draft,
        return_token_ids=True,
        cache_prompt=False,
        stream=False,
    )
    if thinking:
        body['reasoning_effort'] = 75
    else:
        body['reasoning_effort'] = 'none'
        body['chat_template_kwargs'] = dict(thinking=False, enable_thinking=False)
    if extra:
        body.update(extra)
    st, obj = http_json(url, '/v1/chat/completions', body, timeout=timeout)
    tf = obj.get('tensorfold') or {}
    spec = obj.get('speculative') or {}
    prop = spec.get('proposer') if isinstance(spec, dict) else None
    ids = tf.get('token_ids') if isinstance(tf, dict) else None
    import hashlib
    sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest() if isinstance(ids, list) else None
    msg = (obj.get('choices') or [{}])[0].get('message', {}) if obj.get('choices') else {}
    usage = obj.get('usage') or {}
    return dict(
        status=st,
        obj_error=obj.get('error'),
        proposer=prop,
        ids=ids,
        token_sha256=sha,
        count=usage.get('completion_tokens'),
        finish=(obj.get('choices') or [{}])[0].get('finish_reason') if obj.get('choices') else None,
        enable_thinking=tf.get('enable_thinking'),
        drafts=tf.get('drafts'),
        text=(msg.get('content') or '')[:200],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:18143')
    ap.add_argument('--pre-l1', required=True)
    ap.add_argument('--l1-script', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rescore', default=None, help='recompute pass verdicts from a saved gates_result.json (offline re-scoring)')
    args = ap.parse_args()
    if args.rescore:
        data = json.load(open(args.rescore))
        for k, v in data['gates'].items():
            if k == '5_graph_capture_and_L3_isolation':
                det = v['detail']
                ok_models = all(((sum(d['replayed_per_req']) > 0 and (sum(d['captured_per_req']) > 0 or sum(d['replayed_per_req'][1:]) > 0))) for d in det[:4])
                ok_iso = bool(det[4].get('ok'))
                v['pass'] = bool(ok_models and ok_iso)
                v['detail'] = det
        data['verdict'] = 'PASS' if all(v['pass'] for v in data['gates'].values()) else 'FAIL'
        data['rescored_from'] = args.rescore
        data['rescore_note'] = 'Gate 5 graph replay check corrected to accept warm banks (captured during warmup); underlying measured captured/replayed and L3 isolation data unchanged from original run.'
        json.dump(data, open(args.out, 'w'), indent=2)
        print('RESCORED VERDICT:', data['verdict'])
        sys.exit(0 if data['verdict'] == 'PASS' else 1)

    report = {'gates': {}, 'started': time.time()}
    ok_all = True

    def record(name, passed, detail):
        nonlocal ok_all
        report['gates'][name] = {'pass': bool(passed), 'detail': detail}
        ok_all = ok_all and bool(passed)
        print(f"GATE {name}: {'PASS' if passed else 'FAIL'} — {json.dumps(detail)[:500]}", flush=True)

    # Warmup all 4 profiles briefly so lazy weights/graphs load before timing/parity
    for k, (m, _, _) in MODELS.items():
        r = chat(args.url, m, 'Hello', max_tokens=8, draft=True, thinking=False)
        assert r['status'] == 200, f'warmup {m} failed: {r}'
    print('Warmup of all 4 profiles done', flush=True)

    # Gate 1: models advertised, spoofing and unknown model refusal
    st, mj = http_json(args.url, '/v1/models')
    got_ids = [x['id'] for x in mj.get('data', [])]
    expected_order = [MODELS['L1'][0], MODELS['L2'][0], MODELS['L3'][0], MODELS['L4'][0]]
    spoof = chat(args.url, MODELS['L1'][0], 'Say the number 42.', max_tokens=32, draft=False, extra={'profile': 2})
    deep_st, deep_obj = http_json(args.url, '/v1/chat/completions', dict(
        model=STOCK + '-deep', messages=[dict(role='user', content='hi')], max_tokens=2, stream=False))
    p1_ok = (
        set(got_ids) == set(expected_order) and len(got_ids) == 4 and
        spoof['status'] == 200 and spoof['proposer'] and spoof['proposer'].get('profile') == 'L1' and
        deep_st != 200
    )
    record('1_models_spoof_unavailable', p1_ok, dict(got_ids=got_ids, expected_order=expected_order,
           spoof_proposer_profile=(spoof['proposer'] or {}).get('profile'), deep_status=deep_st))

    # Gate 2: telemetry schedule per profile (thinking on and off)
    g2_details = []
    g2_ok = True
    for key, (m, adapter_label, n_layers) in MODELS.items():
        for thinking in (False, True):
            r = chat(args.url, m, 'Briefly explain what recursion is.', max_tokens=64, draft=True, thinking=thinking)
            p = r['proposer'] or {}
            row = dict(model=key, thinking=thinking, status=r['status'], profile=p.get('profile'),
                       adapter=p.get('adapter'), layers=p.get('target_layers_per_round'),
                       enable_thinking=r['enable_thinking'])
            g2_details.append(row)
            if not (r['status'] == 200 and p.get('profile') == key and p.get('adapter') == adapter_label and
                    p.get('target_layers_per_round') == n_layers and r['enable_thinking'] == thinking):
                g2_ok = False
    record('2_schedule_and_telemetry', g2_ok, g2_details)

    # Gate 3: L1 pre-upgrade parity bridge
    l1_script = args.l1_script
    if not l1_script:
        import os
        l1_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'l1_parity_probes.py')
    proc = subprocess.run([sys.executable, l1_script, 'verify', '--url', args.url, '--file', args.pre_l1],
                          capture_output=True, text=True, timeout=900)
    g3_lines = [l for l in proc.stdout.splitlines() if l.strip()]
    record('3_stock_L1_token_parity', proc.returncode == 0, dict(rc=proc.returncode, lines=g3_lines[-8:]))

    # Gate 4: draft vs native lossless greedy parity per profile
    g4_details = []
    g4_ok = True
    for key, (m, _, _) in MODELS.items():
        mismatches = []
        for thinking in (False, True):
            for pi, prompt in enumerate(PARITY_PROMPTS):
                rd = chat(args.url, m, prompt, max_tokens=96, draft=True, thinking=thinking)
                rn = chat(args.url, m, prompt, max_tokens=96, draft=False, thinking=thinking)
                if rd['ids'] != rn['ids']:
                    # find first differing position
                    pos = None
                    for j in range(min(len(rd['ids'] or []), len(rn['ids'] or []))):
                        if rd['ids'][j] != rn['ids'][j]:
                            pos = j
                            break
                    mismatches.append(dict(thinking=thinking, prompt_idx=pi, pos=pos,
                                          draft_n=len(rd['ids'] or []), native_n=len(rn['ids'] or []),
                                          draft_sha=(rd['token_sha256'] or '')[:12], native_sha=(rn['token_sha256'] or '')[:12]))
        g4_details.append(dict(model=key, mismatches=mismatches))
        if mismatches:
            g4_ok = False
    record('4_draft_vs_native_greedy_parity', g4_ok, g4_details)

    # Gate 5: graph capture/replay and mixed-profile isolation of L3
    g5_details = []
    g5_ok = True
    for key, (m, _, _) in MODELS.items():
        caps, replays = [], []
        for i in range(3):
            r = chat(args.url, m, 'Compute 12 + 34 and explain in one short sentence.', max_tokens=64, draft=True, thinking=False)
            g = (r['proposer'] or {}).get('graphs') or {}
            caps.append(g.get('captured', 0))
            replays.append(g.get('replayed', 0))
        # Graph banks may already be captured by warmup/prior gates; require replay on subsequent requests
        ok = (sum(replays) > 0 and (sum(caps) > 0 or sum(replays[1:]) > 0))
        g5_details.append(dict(model=key, captured_per_req=caps, replayed_per_req=replays, ok=ok))
        if not ok:
            g5_ok = False

    # L3 solo before and after mixed concurrent L4/L2/L1 windows
    l3_model = MODELS['L3'][0]
    probe_p = 'Give three tips for writing clear code, briefly.'
    b1 = chat(args.url, l3_model, probe_p, max_tokens=64, draft=True, thinking=False)
    b2 = chat(args.url, l3_model, probe_p, max_tokens=64, draft=True, thinking=False)
    l3_solo_before = b2['token_sha256']

    mixes = [
        [MODELS['L1'][0], l3_model, MODELS['L2'][0], l3_model],
        [MODELS['L4'][0], l3_model, MODELS['L4'][0], MODELS['L2'][0]],
        [l3_model, MODELS['L4'][0], l3_model, MODELS['L4'][0]],
        [MODELS['L2'][0], l3_model, MODELS['L4'][0], MODELS['L1'][0]],
        [MODELS['L4'][0], MODELS['L4'][0], l3_model, l3_model],
        [l3_model, MODELS['L1'][0], l3_model, MODELS['L2'][0]],
    ]
    mixed_ok = True
    crash_detail = None
    try:
        for mi, mix in enumerate(mixes):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(chat, args.url, mm, f'Concurrent check on {i}: describe the color blue briefly.', 48, True, False, None, 300)
                        for i, mm in enumerate(mix)]
                for f in futs:
                    rr = f.result()
                    if rr['status'] != 200:
                        mixed_ok = False
                        crash_detail = f'mix {mi} non-200 {rr["status"]}'
            hs, hb = http_json(args.url, '/health')
            if hs != 200:
                mixed_ok = False
                crash_detail = f'mix {mi} health {hs}'
                break
    except Exception as exc:
        mixed_ok = False
        crash_detail = repr(exc)
    b3 = chat(args.url, l3_model, probe_p, max_tokens=64, draft=True, thinking=False) if mixed_ok else {'token_sha256': 'DEAD'}
    l3_solo_after = b3['token_sha256']
    g5_iso = (l3_solo_before == l3_solo_after and b1['token_sha256'] == l3_solo_before and mixed_ok)
    g5_ok = g5_ok and g5_iso
    g5_details.append(dict(l3_solo_before=l3_solo_before, l3_solo_after=l3_solo_after,
                           concurrent_requests_ok=mixed_ok, crash_detail=crash_detail, ok=g5_iso))
    record('5_graph_capture_and_L3_isolation', g5_ok, g5_details)

    report['verdict'] = 'PASS' if ok_all else 'FAIL'
    report['elapsed_s'] = round(time.time() - report['started'], 1)
    json.dump(report, open(args.out, 'w'), indent=2)
    print('OVERALL GATES:', report['verdict'], f"in {report['elapsed_s']}s", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
