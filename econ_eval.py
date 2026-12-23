#!/usr/bin/env python3
"""M1 wall-time and GPU-joule evaluator (plan §8.2, §8.5).

Pure stdlib. Run on strix4 alongside economics_power.py (pass --kit-dir to import it).
Fixes vs economics.py:
  1. thinking ON is first-class (reasoning_effort int 1..100, or "none" for off).
  2. ttft_ms timestamps first token of EITHER reasoning_content or content;
     answer_start_ms tracks first content token separately.
  3. Per-task (serial C1) pair GPU joules from BOTH nodes' amdgpu PPT, with failed/unsolved
     tasks included in both joule and wall numerators for J/solved and Wall/solved.
  4. GPU-domain joules only (not AC wall); mean idle pair watts recorded for sensitivity.
  5. Interleaved rotating quartets so adapter identity is decorrelated from thermal drift
     and NVMe slow-mode episodes; /proc/diskstats read-latency deltas recorded per task.
"""
import argparse
import collections
import concurrent.futures
import fractions
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------- Graders (deterministic, safe) ----------------

_NUM_RE = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:/\d+(?:\.\d+)?)?')


def _safe_arith(s):
    """Evaluate simple arithmetic (fractions, +,-,*,/,//,** , parens) via AST whitelist."""
    import ast
    tree = ast.parse(s, mode='eval')

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return fractions.Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.FloorDiv):
                return a // b
            if isinstance(node.op, ast.Pow) and abs(b) <= 100:
                return a ** int(b)
        raise ValueError('unsupported')

    return ev(tree)


def _norm_frac(s):
    s = s.strip().rstrip('.$,').replace(',', '').replace('$', '')
    s = re.sub(r'^\\dfrac', '', s)
    m = re.match(r'^\{(-?\d+)\}\{(-?\d+)\}$', s)
    if m:
        return fractions.Fraction(int(m.group(1)), int(m.group(2)))
    if '/' in s and re.match(r'^-?\d+/-?\d+$', s.replace(' ', '')):
        a, b = s.replace(' ', '').split('/')
        return fractions.Fraction(int(a), int(b))
    return fractions.Fraction(s)


def grade_math(answer_text, expected):
    if not answer_text.strip():
        return False
    txt = answer_text
    # prefer boxed or <answer> content
    m = re.findall(r'<answer>(.*?)</answer>', txt, flags=re.S)
    if m:
        txt = m[-1]
    bm = re.findall(r'\\boxed\{([^}]+)\}', txt)
    cand = bm[-1] if bm else None
    target = str(expected).strip()
    try:
        want = _safe_arith(target) if re.match(r'^[\d\s+\-*/().]+$', target) else _norm_frac(target)
    except Exception:
        return False
    cands = []
    if cand:
        cands.append(cand)
    # last numeric expression line candidates
    tail = txt[-500:]
    for line in reversed(tail.splitlines()):
        line = line.strip().rstrip('.')
        if line:
            cands.append(line)
    for c in cands[:6]:
        s = c.strip().replace('`', '').replace('*', '*')
        s = re.sub(r'\*\*', '', s) if '**' in s and s.count('**') == 2 else s
        s = s.strip()
        try:
            if re.match(r'^-?\\?\d', s) or re.match(r'^-?\d', s):
                if re.match(r'^-?\d+(?:/\d+)?\s*[-+]\s*\d', s):
                    val = _safe_arith(s)
                elif re.match(r'^-?\d+(\.\d+)?\s*/\s*-?\d+$', s.replace(' ', '')):
                    val = _norm_frac(s)
                elif re.match(r'^-?\d+(?:\.\d+)?$', s):
                    val = fractions.Fraction(s)
                else:
                    nums = _NUM_RE.findall(s)
                    if not nums:
                        continue
                    val = fractions.Fraction(nums[-1])
            else:
                continue
            if abs(val - want) < fractions.Fraction(1, 10 ** 9):
                return True
        except Exception:
            continue
    return False


def _extract_code(text):
    blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, flags=re.S)
    if blocks:
        return blocks[-1]
    return text


def grade_python(answer_text, tests_code):
    code = _extract_code(answer_text)
    with tempfile.TemporaryDirectory(prefix='m1_py_') as d:
        p = os.path.join(d, 'test.py')
        with open(p, 'w') as f:
            f.write(code + '\n\n' + tests_code + '\n')
        try:
            r = subprocess.run([sys.executable, '-B', 'test.py'], cwd=d, capture_output=True, text=True, timeout=5)
            return r.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False


def _extract_json(text):
    m = re.findall(r'```(?:json)?\s*\n(.*?)```', text, flags=re.S)
    candidates = m + [text]
    for c in candidates:
        c = c.strip()
        try:
            return json.loads(c)
        except Exception:
            pass
        a = c.find('{')
        b = c.rfind('}')
        if a >= 0 and b > a:
            try:
                return json.loads(c[a:b + 1])
            except Exception:
                pass
    return None


def grade_json(text, expected_obj):
    val = _extract_json(text)
    return val is not None and json.dumps(val, sort_keys=True, separators=(',', ':')) == json.dumps(expected_obj, sort_keys=True, separators=(',', ':'))


def grade_mcq(text, expected_letter):
    m = re.findall(r'(?:ANSWER|Answer|answer)\s*[:=]?\s*\(?([A-D])\)?', text)
    if m:
        return m[-1].upper() == expected_letter.upper()
    letters = re.findall(r'\b([A-D])\b', text[-120:])
    return bool(letters) and letters[-1].upper() == expected_letter.upper()


def grade_task(task, answer_text, finish_reason):
    if task.get('allow_length', False):
        fin_ok = finish_reason in ('stop', 'length')
    else:
        fin_ok = finish_reason == 'stop'
    if not fin_ok:
        return False
    kind = task['kind']
    if kind == 'math':
        return grade_math(answer_text, task['expected'])
    if kind == 'python':
        return grade_python(answer_text, task['tests'])
    if kind == 'json':
        return grade_json(answer_text, task['expected'])
    if kind == 'mcq':
        return grade_mcq(answer_text, task['expected'])
    raise ValueError(f'unknown task kind {kind}')


# ---------------- NVMe diskstats ----------------

def diskstats_nvme():
    tot = {'reads': 0, 'sectors': 0, 'ms_reading': 0}
    with open('/proc/diskstats') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 7 and re.match(r'^nvme\d+n\d+$', parts[2]):
                tot['reads'] += int(parts[3])
                tot['sectors'] += int(parts[5])
                tot['ms_reading'] += int(parts[6])
    return tot


# ---------------- Single streaming request ----------------

def run_stream(url, model, task, opts):
    thinking_on = opts['thinking'] == 'on'
    draft = not opts['native']
    messages = task['messages'] if 'messages' in task else [dict(role='user', content=task['prompt'])]
    params = dict(
        model=model,
        messages=messages,
        temperature=0,
        seed=471,
        max_tokens=opts['max_tokens'],
        draft=draft,
        return_token_ids=True,
        reasoning_effort=(opts['reasoning_effort'] if thinking_on else 'none'),
        cache_prompt=opts['cache_prompt'],
        stream=True,
        stream_options=dict(include_usage=True),
    )
    if not thinking_on:
        params['chat_template_kwargs'] = dict(thinking=False, enable_thinking=False)

    start_t = time.monotonic()
    t_http_ok = None
    t_first_token = None
    t_first_content = None
    parts_r, parts_c = [], []
    finish = None
    usage = {}
    tf = {}
    spec = {}
    ev_model = model
    error = None
    req = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions',
                                 data=json.dumps(params).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=opts['timeout']) as resp:
            t_http_ok = time.monotonic()
            for raw in resp:
                line = raw.strip()
                if not line.startswith(b'data:'):
                    continue
                payload = line[5:].strip()
                if payload == b'[DONE]':
                    break
                ev = json.loads(payload)
                if 'error' in ev:
                    error = str(ev['error'])
                    break
                if ev.get('model'):
                    ev_model = ev['model']
                for ch in ev.get('choices', []):
                    d = ch.get('delta', {})
                    rc = d.get('reasoning_content')
                    cc = d.get('content')
                    now = time.monotonic()
                    if rc:
                        if t_first_token is None:
                            t_first_token = now
                        parts_r.append(rc)
                    if cc:
                        if t_first_token is None:
                            t_first_token = now
                        if t_first_content is None:
                            t_first_content = now
                        parts_c.append(cc)
                    if ch.get('finish_reason'):
                        finish = ch['finish_reason']
                if isinstance(ev.get('tensorfold'), dict) and ev['tensorfold']:
                    tf = ev['tensorfold']
                if ev.get('usage'):
                    usage = ev['usage']
                if ev.get('speculative'):
                    spec = ev['speculative']
    except Exception as exc:
        error = repr(exc)

    end_t = time.monotonic()
    ids = tf.get('token_ids')
    token_ids_len = len(ids) if isinstance(ids, list) else None
    count = usage.get('completion_tokens')
    settings_ok = True
    if error is None:
        if ev_model != model:
            settings_ok = False
            error = f'reply model {ev_model} != requested {model}'
        if token_ids_len is not None and count is not None and count != token_ids_len:
            settings_ok = False
            error = f'completion_tokens {count} != len(token_ids) {token_ids_len}'
        if 'drafts' in tf and tf['drafts'] is not None and tf['drafts'] != draft:
            settings_ok = False
            error = f"tf.drafts {tf['drafts']} != {draft}"
        if 'enable_thinking' in tf and tf['enable_thinking'] is not None and tf['enable_thinking'] != thinking_on:
            settings_ok = False
            error = f"tf.enable_thinking {tf['enable_thinking']} != {thinking_on}"

    answer = ''.join(parts_c)
    reasoning = ''.join(parts_r)
    ttft_ms = (t_first_token - start_t) * 1000 if t_first_token is not None else None
    answer_start_ms = (t_first_content - start_t) * 1000 if t_first_content is not None else None
    prefill_s = tf.get('prefill_seconds')
    decode_s = (end_t - (t_first_token or end_t)) if t_first_token is not None else None
    succ = (error is None and settings_ok and count is not None and
            grade_task(task, answer, finish))
    token_sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest() if isinstance(ids, list) else None
    proposer = (spec.get('proposer') if isinstance(spec, dict) else None)
    return dict(
        model=model,
        task_id=task['id'],
        wall_s=round(end_t - start_t, 4),
        ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
        answer_start_ms=round(answer_start_ms, 2) if answer_start_ms is not None else None,
        prefill_s=prefill_s,
        decode_s=round(decode_s, 4) if decode_s is not None else None,
        decode_tps=round((count - 1) / (end_t - t_first_token), 2) if (count and count > 1 and t_first_token) else None,
        prompt_tokens=usage.get('prompt_tokens'),
        cached_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0),
        completion_tokens=count,
        reasoning_chars=len(reasoning),
        answer_chars=len(answer),
        token_sha256=token_sha,
        finish=finish,
        success=bool(succ),
        cap_hit=(finish == 'length'),
        speculative=spec,
        proposer_summary={k: proposer.get(k) for k in ('profile', 'adapter', 'target_layers_per_round', 'drafted', 'accepted') if isinstance(proposer, dict) and k in proposer} if proposer else None,
        tensorfold_meta={k: v for k, v in tf.items() if k != 'token_ids'},
        error=error,
    )


# ---------------- Power measurement wrapper ----------------

def with_power(work_fn):
    import economics_power as ep
    return ep.measure(work_fn)


def solve_one_measured(url, model, task, opts):
    """Wrap one serial C1 task in ep.measure() and pair_joules()."""
    box = {}

    def work(start_mono):
        r = run_stream(url, model, task, opts)
        box['r'] = r
        return r

    r, duration, nodes = with_power(work)
    n4 = nodes['strix4']['joules']
    n3 = nodes['strix3']['joules']
    pj = None
    if n4 is not None and n3 is not None:
        pj = n4 + n3
    r['wall_s_measured'] = round(duration, 4)
    r['pair_joules'] = round(pj, 2) if pj is not None else None
    r['pair_joules_strix4'] = round(n4, 2) if n4 is not None else None
    r['pair_joules_strix3'] = round(n3, 2) if n3 is not None else None
    r['power_error'] = [nodes[n]['error'] for n in ('strix4', 'strix3') if nodes[n]['error']]
    r['wall_s'] = round(duration, 4)  # power-window wall seconds (client-monotonic window around full task)
    return r


# ---------------- Statistics (stdlib) ----------------

def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(values_a, values_b=None, n=10000, seed=12345):
    """CI for mean(a) or mean(a-b) paired by index. Returns (lo, hi)."""
    rnd = random.Random(seed)
    if not values_a:
        return (None, None)
    idx_range = list(range(len(values_a)))
    stats = []
    for _ in range(n):
        samp = [rnd.choice(idx_range) for _ in idx_range]
        if values_b is None:
            stats.append(mean([values_a[i] for i in samp]))
        else:
            stats.append(mean([values_a[i] - values_b[i] for i in samp]))
    stats.sort()
    return (round(stats[int(0.025 * n)], 4), round(stats[min(n - 1, int(0.975 * n))], 4))


def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar on discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # 2 * sum_{i=0}^{k} C(n,i) * 0.5^n, capped at 1
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** (n - 1))
    return min(1.0, prob)


def summarize_rows(rows, idle_pair_w=None):
    by_model = collections.defaultdict(list)
    for r in rows:
        if r.get('scenario', 'C1') == 'C1':
            by_model[r['model']].append(r)
    summary = {}
    for m, rs in by_model.items():
        n = len(rs)
        s = sum(1 for r in rs if r['success'])
        J = sum(r['pair_joules'] for r in rs if r['pair_joules'] is not None)
        W = sum(r['wall_s'] for r in rs)
        ttfts = [r['ttft_ms'] for r in rs if r['ttft_ms'] is not None]
        summary[m] = dict(
            tasks=n,
            solved=s,
            success_rate=round(s / n, 4) if n else 0,
            cap_hit_rate=round(sum(1 for r in rs if r.get('cap_hit')) / n, 4) if n else 0,
            wall_s_per_solved=round(W / s, 2) if s else None,
            j_per_solved=round(J / s, 1) if s and J else None,
            j_per_solved_idle_sub=round((J - idle_pair_w * W) / s, 1) if (s and J and idle_pair_w is not None) else None,
            mean_ttft_ms=round(mean(ttfts), 1) if ttfts else None,
            mean_tokens=round(mean([r['completion_tokens'] or 0 for r in rs]), 1),
            ssd_flags=sum(1 for r in rs if (r.get('ssd_ms_reading_delta') or 0) > 3000),
            errors=sum(1 for r in rs if r.get('error')),
        )
    # pairwise comparisons vs first model
    models = list(by_model.keys())
    comparisons = {}
    if models:
        ref = models[0]
        ref_by_task = {r['task_id']: r for r in by_model[ref]}
        for m in models[1:]:
            m_by_task = {r['task_id']: r for r in by_model[m]}
            common = sorted(set(ref_by_task) & set(m_by_task))
            if not common:
                continue
            d_wall, d_j, b, c = [], [], 0, 0
            for t in common:
                a, x = ref_by_task[t], m_by_task[t]
                d_wall.append(a['wall_s'] - x['wall_s'])
                if a.get('pair_joules') is not None and x.get('pair_joules') is not None:
                    d_j.append(a['pair_joules'] - x['pair_joules'])
                if a['success'] and not x['success']:
                    b += 1
                elif not a['success'] and x['success']:
                    c += 1
            comparisons[f'{m} vs {ref}'] = dict(
                common_tasks=len(common),
                delta_wall_s_paired_mean=round(mean(d_wall), 3),
                delta_wall_ci95=bootstrap_ci(d_wall),
                delta_joules_paired_mean=round(mean(d_j), 1) if d_j else None,
                delta_joules_ci95=bootstrap_ci(d_j) if d_j else (None, None),
                mcnemar_b_ref_only=b,
                mcnemar_c_arm_only=c,
                mcnemar_p=round(mcnemar_exact_p(b, c), 4),
            )
    return dict(per_model=summary, comparisons=comparisons)


def write_markdown_summary(path, summary, meta):
    lines = [f'# M1 econ_eval summary — {meta.get("scenario_label", "C1")}',
             '', f'- URL: `{meta.get("url")}`',
             f'- Thinking: `{meta.get("thinking")}` (reasoning_effort={meta.get("reasoning_effort")}), draft={meta.get("draft")}',
             f'- max_tokens={meta.get("max_tokens")}, cache_prompt={meta.get("cache_prompt")}, mean idle pair GPU W={meta.get("idle_pair_W")}',
             f'- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.',
             '', '## Per-profile results', '',
             '| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean TTFT ms | Mean tokens | SSD flags |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m, s in summary['per_model'].items():
        lines.append(f"| `{m}` | {s['solved']}/{s['tasks']} | {s['success_rate']:.1%} | {s['cap_hit_rate']:.1%} | "
                     f"{s['wall_s_per_solved']} | {s['j_per_solved']} | {s['j_per_solved_idle_sub']} | {s['mean_ttft_ms']} | {s['mean_tokens']} | {s['ssd_flags']} |")
    lines += ['', '## Paired comparisons (positive delta = reference is slower/more joules; i.e. positive favors second-named arm)', '',
              '| Comparison | Common | Δ Wall s (ref − arm) [95% CI] | Δ J (ref − arm) [95% CI] | McNemar b/c (p) |',
              '|---|---:|---|---|---|']
    for k, c in summary['comparisons'].items():
        lines.append(f"| {k} | {c['common_tasks']} | {c['delta_wall_s_paired_mean']} {c['delta_wall_ci95']} | {c['delta_joules_paired_mean']} {c['delta_joules_ci95']} | {c['mcnemar_b_ref_only']}/{c['mcnemar_c_arm_only']} (p={c['mcnemar_p']}) |")
    open(path, 'w').write('\n'.join(lines) + '\n')


# ---------------- Main driver ----------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--url', default='http://127.0.0.1:18143')
    ap.add_argument('--models', required=True, help='comma-separated model IDs in baseline-first order')
    ap.add_argument('--panel', required=True, help='JSON list of tasks')
    ap.add_argument('--out', required=True, help='output JSONL path')
    ap.add_argument('--summary', default=None, help='optional markdown summary path')
    ap.add_argument('--thinking', choices=['on', 'off'], default='on')
    ap.add_argument('--reasoning-effort', type=int, default=75)
    ap.add_argument('--max-tokens', type=int, default=8192)
    ap.add_argument('--native', action='store_true', help='draft=False')
    ap.add_argument('--cache-prompt', action='store_true', default=False)
    ap.add_argument('--quartets', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='max tasks per model (for smoke/pilot)')
    ap.add_argument('--concurrency', type=int, default=1, help='1 = serial C1 per-task joules; >1 = homogeneous C4-style batches')
    ap.add_argument('--timeout', type=int, default=900)
    args = ap.parse_args()

    opts = dict(thinking=args.thinking, reasoning_effort=args.reasoning_effort, max_tokens=args.max_tokens,
                native=args.native, cache_prompt=args.cache_prompt, timeout=args.timeout)
    models = [m.strip() for m in args.models.split(',') if m.strip()]
    panel = json.load(open(args.panel))
    if args.limit:
        panel = panel[:args.limit]

    # Idle power baseline (20 s)
    print('Measuring 20 s idle pair GPU power baseline...', flush=True)
    try:
        _, idle_dur, idle_nodes = with_power(lambda _s: time.sleep(20.0))
        ij4 = idle_nodes['strix4']['joules']
        ij3 = idle_nodes['strix3']['joules']
        idle_pair_w = (ij4 + ij3) / idle_dur if (ij4 is not None and ij3 is not None) else None
    except Exception as e:
        idle_pair_w = None
        print('Idle power measurement failed:', e, flush=True)
    print(f'Mean idle pair GPU W = {idle_pair_w}', flush=True)

    out_rows = []
    t0 = time.time()
    with open(args.out, 'w') as out_f:
        if args.concurrency == 1:
            # Rotating quartets: Q slices of the task list, cycling model order each slice
            qn = max(1, min(args.quartets, len(panel)))
            chunks = [panel[i::qn] for i in range(qn)]
            for q in range(qn):
                order = [models[(i + q) % len(models)] for i in range(len(models))]
                for m in order:
                    for t in chunks[q]:
                        ds0 = diskstats_nvme()
                        r = solve_one_measured(args.url, m, t, opts)
                        ds1 = diskstats_nvme()
                        r.update(
                            scenario='C1',
                            profile=m,
                            params_sha256=hashlib.sha256(json.dumps(opts, sort_keys=True).encode()).hexdigest(),
                            start_epoch=round(t0, 3),
                            panel_id=t['id'],
                            task_id=t['id'],
                            prompt_sha256=hashlib.sha256(json.dumps(t.get('messages') or t.get('prompt')).encode()).hexdigest(),
                            nvme_read_bytes_delta=(ds1['sectors'] - ds0['sectors']) * 512,
                            nvme_reads_delta=ds1['reads'] - ds0['reads'],
                            ssd_ms_reading_delta=ds1['ms_reading'] - ds0['ms_reading'],
                            thinking=args.thinking,
                        )
                        out_f.write(json.dumps(r) + '\n')
                        out_f.flush()
                        print(f"q{q} {m[-22:]:22s} {t['id']:12s} ok={int(r['success'])} wall={r['wall_s']:.1f}s tok={r['completion_tokens']} fin={r['finish']} J={r['pair_joules']} ttft_ms={r['ttft_ms']}", flush=True)
                        out_rows.append(r)
        else:
            # Homogeneous concurrency batches per model
            c = args.concurrency
            for m in models:
                for b0 in range(0, len(panel), c):
                    batch = panel[b0:b0 + c]

                    def run_batch(_s):
                        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                            futs = [ex.submit(run_stream, args.url, m, t, opts) for t in batch]
                            return [f.result() for f in futs]

                    t_wall0 = time.monotonic()
                    _, batch_dur, nodes = with_power(run_batch)
                    batch_wall = time.monotonic() - t_wall0
                    n4, n3 = nodes['strix4']['joules'], nodes['strix3']['joules']
                    for idx, r in enumerate(batch):
                        r.update(
                            scenario=f'C{c}',
                            profile=m,
                            task_id=batch[idx]['id'],
                            model=m,
                            pair_joules=None,  # per-batch energy recorded on batch summary; per-task attribution undefined
                            batch_wall_s=round(batch_wall, 3),
                            batch_joules=(n4 + n3) if (n4 is not None and n3 is not None) else None,
                            thinking=args.thinking,
                        )
                        out_f.write(json.dumps(r) + '\n')
                    print(f'C{c} {m}: batch {b0}..{b0+len(batch)-1} wall={batch_wall:.1f}s J={(n4+n3) if (n4 is not None and n3 is not None) else None}', flush=True)

    scenario_label = f'C{args.concurrency} {"DSpark" if not args.native else "native"} thinking-{args.thinking}'
    summary = summarize_rows(out_rows, idle_pair_w) if args.concurrency == 1 else {'note': 'batch mode rows written; aggregate from batch_joules/batch_wall_s per batch'}
    meta = dict(url=args.url, thinking=args.thinking, reasoning_effort=args.reasoning_effort,
                draft=not args.native, max_tokens=args.max_tokens, cache_prompt=args.cache_prompt,
                idle_pair_W=round(idle_pair_w, 2) if idle_pair_w else None, scenario_label=scenario_label)
    summary['meta'] = meta
    sp = args.summary or (args.out + '.summary.json')
    json.dump(summary, open(sp, 'w'), indent=2)
    if args.summary and args.summary.endswith('.md'):
        write_markdown_summary(args.summary, summary, meta)
    print('SUMMARY:', json.dumps(summary['per_model'] if 'per_model' in summary else summary), flush=True)


if __name__ == '__main__':
    main()
