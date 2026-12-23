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


def health_live(url):
    with urllib.request.urlopen(url.rstrip('/') + '/health', timeout=5) as resp:
        h = json.load(resp)
    lv = h.get('live', {})
    return dict(conn=lv.get('connections', 0), waiting=lv.get('waiting', 0),
                prefilling=lv.get('prefilling', 0), decoding=lv.get('decoding', 0))


def metrics_finished_counts(url):
    txt = urllib.request.urlopen(url.rstrip('/') + '/metrics', timeout=10).read().decode()
    out = {}
    for line in txt.splitlines():
        if line.startswith('tensorfold:request_decode_seconds_count ') or line.startswith('tensorfold:request_prefill_seconds_count '):
            k, v = line.split()[:2]
            out[k] = float(v)
    return out


class ContamMonitor:
    """Polls /health while a task runs and checks finished-request counts before/after."""

    def __init__(self, url, interval=0.5):
        self.url = url
        self.interval = interval
        self.stop_ev = threading.Event()
        self.th = None
        self.max_conn = 0
        self.max_waiting = 0
        self.max_pd = 0
        self.samples = 0
        self.m0 = None
        self.m1 = None
        self.poll_error = None

    def start(self):
        try:
            self.m0 = metrics_finished_counts(self.url)
        except Exception:
            self.m0 = None
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        return self

    def _run(self):
        while not self.stop_ev.is_set():
            try:
                s = health_live(self.url)
                self.max_conn = max(self.max_conn, s['conn'])
                self.max_waiting = max(self.max_waiting, s['waiting'])
                self.max_pd = max(self.max_pd, s['prefilling'] + s['decoding'])
                self.samples += 1
            except Exception as exc:
                self.poll_error = repr(exc)
            self.stop_ev.wait(self.interval)

    def stop(self):
        self.stop_ev.set()
        if self.th is not None:
            self.th.join(timeout=5)
        try:
            self.m1 = metrics_finished_counts(self.url)
        except Exception:
            self.m1 = None
        reasons = []
        if self.max_conn > 1:
            reasons.append(f'health max_conn={self.max_conn}')
        if self.max_waiting > 0:
            reasons.append(f'health max_waiting={self.max_waiting}')
        if self.max_pd > 1:
            reasons.append(f'health max_prefilling_plus_decoding={self.max_pd}')
        d_count = None
        if self.m0 and self.m1 and 'tensorfold:request_decode_seconds_count' in self.m0 and 'tensorfold:request_decode_seconds_count' in self.m1:
            d_count = self.m1['tensorfold:request_decode_seconds_count'] - self.m0['tensorfold:request_decode_seconds_count']
            if d_count > 1:
                reasons.append(f'request_decode_seconds_count delta={d_count} > 1 (other finished request overlapped)')
        return dict(contaminated=bool(reasons), contam_reasons=reasons,
                    max_conns=self.max_conn, max_waiting=self.max_waiting, max_prefill_decode=self.max_pd,
                    health_polls=self.samples, finished_decode_delta=d_count)


def wait_solo(url, max_wait_s=120):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        try:
            s = health_live(url)
            if s['conn'] == 0 and s['waiting'] == 0 and s['prefilling'] == 0 and s['decoding'] == 0:
                return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def solve_one_measured(url, model, task, opts):
    """Wrap one serial C1 task in ep.measure() and pair_joules(), with contamination monitor."""
    def work(start_mono):
        mon = ContamMonitor(url, interval=opts.get('contam_poll', 0.5)).start() if opts.get('contam_check') else None
        try:
            r = run_stream(url, model, task, opts)
        finally:
            cstats = mon.stop() if mon is not None else {}
        r.update(cstats)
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


def _agg_block(rs, idle_pair_w):
    n = len(rs)
    s = sum(1 for r in rs if r['success'])
    has_j = all(r.get('pair_joules') is not None for r in rs)
    J = sum(r.get('pair_joules') or 0 for r in rs)
    W = sum(r['wall_s'] for r in rs)
    ttfts = [r['ttft_ms'] for r in rs if r.get('ttft_ms') is not None]
    return dict(
        tasks=n,
        solved=s,
        success_rate=round(s / n, 4) if n else 0,
        cap_hit_rate=round(sum(1 for r in rs if r.get('cap_hit')) / n, 4) if n else 0,
        wall_s_per_solved=round(W / s, 2) if s else None,
        j_per_solved=round(J / s, 1) if (s and has_j) else None,
        j_per_solved_idle_sub=round((J - idle_pair_w * W) / s, 1) if (s and has_j and idle_pair_w is not None) else None,
        mean_ttft_ms=round(mean(ttfts), 1) if ttfts else None,
        mean_tokens=round(mean([r['completion_tokens'] or 0 for r in rs]), 1),
        ssd_flags=sum(1 for r in rs if (r.get('ssd_ms_reading_delta') or 0) > 3000),
        errors=sum(1 for r in rs if r.get('error')),
    )


def summarize_rows(rows, idle_pair_w=None):
    by_model = collections.defaultdict(dict)
    contaminated_finals = collections.Counter()
    for r in rows:
        if r.get('scenario', 'C1') != 'C1' or r.get('final_attempt') is False:
            continue
        by_model[r['model']][r['task_id']] = r
        if r.get('contaminated'):
            contaminated_finals[r['model']] += 1

    summary = {m: _agg_block(list(rs.values()), idle_pair_w) for m, rs in by_model.items()}
    for m, d in summary.items():
        d['contaminated_final_tasks'] = contaminated_finals[m]

    models = list(by_model.keys())
    comparisons = {}
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m, ref = models[j], models[i]
            rm, mm = by_model[ref], by_model[m]
            common = sorted(t for t in (set(rm) & set(mm))
                            if not rm[t].get('contaminated') and not mm[t].get('contaminated')
                            and not rm[t].get('error') and not mm[t].get('error'))
            if not common:
                continue
            ref_rs, m_rs = [rm[t] for t in common], [mm[t] for t in common]
            d_wall, d_j, b, c = [], [], 0, 0
            for a, x in zip(ref_rs, m_rs):
                d_wall.append(a['wall_s'] - x['wall_s'])
                if a.get('pair_joules') is not None and x.get('pair_joules') is not None:
                    d_j.append(a['pair_joules'] - x['pair_joules'])
                if a['success'] and not x['success']:
                    b += 1
                elif not a['success'] and x['success']:
                    c += 1
            n_c = len(common)
            ar, am = _agg_block(ref_rs, idle_pair_w), _agg_block(m_rs, idle_pair_w)
            comparisons[f'{m} vs {ref}'] = dict(
                common_clean_tasks=n_c,
                ref_solved=ar['solved'], arm_solved=am['solved'],
                ref_success_rate=ar['success_rate'], arm_success_rate=am['success_rate'],
                ref_wall_s_per_solved=ar['wall_s_per_solved'], arm_wall_s_per_solved=am['wall_s_per_solved'],
                ref_j_per_solved=ar['j_per_solved'], arm_j_per_solved=am['j_per_solved'],
                ref_cap_rate=ar['cap_hit_rate'], arm_cap_rate=am['cap_hit_rate'],
                delta_wall_s_paired_mean=round(mean(d_wall), 3),
                delta_wall_ci95=bootstrap_ci(d_wall),
                delta_joules_paired_mean=round(mean(d_j), 1) if d_j else None,
                delta_joules_ci95=bootstrap_ci(d_j) if d_j else (None, None),
                mcnemar_b_ref_only=b, mcnemar_c_arm_only=c,
                mcnemar_p=round(mcnemar_exact_p(b, c), 4),
            )
    global_clean = {}
    common_all_n = 0
    if models:
        common_all = sorted(set.intersection(*(set(by_model[m]) for m in models)))
        common_all = [t for t in common_all if all(not by_model[m][t].get('contaminated') and not by_model[m][t].get('error') for m in models)]
        common_all_n = len(common_all)
        for m in models:
            global_clean[m] = _agg_block([by_model[m][t] for t in common_all], idle_pair_w)
    return dict(per_model_clean_final=summary, on_global_common_clean_set=global_clean,
                global_common_clean_n=common_all_n, comparisons=comparisons)


def write_markdown_summary(path, summary, meta):
    lines = [f'# Stage A econ_eval summary — {meta.get("scenario_label", "C1")}',
             '', f'- URL: `{meta.get("url")}`',
             f'- Thinking: `{meta.get("thinking")}` (reasoning_effort={meta.get("reasoning_effort")}), draft={meta.get("draft")}',
             f'- max_tokens={meta.get("max_tokens")}, cache_prompt={meta.get("cache_prompt")}, mean idle pair GPU W={meta.get("idle_pair_W")}',
             '- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.',
             '- Contamination rule: final attempt excluded from clean analysis only if overlapping external clients were detected (health conn>1 / waiting>0 / pd>1 or other finished decode requests). Final attempt taken after up to --max-retries retries.',
             '', f'## Global common clean set (identical {summary.get("global_common_clean_n", 0)} tasks completed cleanly by ALL arms)', '',
             '| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean tokens |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m, s in summary.get('on_global_common_clean_set', {}).items():
        lines.append(f"| `{m}` | {s['solved']}/{s['tasks']} | {s['success_rate']:.1%} | {s['cap_hit_rate']:.1%} | "
                     f"{s['wall_s_per_solved']} | {s['j_per_solved']} | {s['j_per_solved_idle_sub']} | {s['mean_tokens']} |")
    lines += ['', '## Per-model clean final attempts (each model on its own uncontaminated tasks)', '',
              '| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Contaminated finals excluded |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for m, s in summary.get('per_model_clean_final', {}).items():
        lines.append(f"| `{m}` | {s['solved']}/{s['tasks']} | {s['success_rate']:.1%} | {s['cap_hit_rate']:.1%} | {s['wall_s_per_solved']} | {s['j_per_solved']} | {s['contaminated_final_tasks']} |")
    lines += ['', '## Pairwise comparisons on each pair\'s common clean task set (Δ = ref − arm, positive favors arm)', '',
              '| Comparison | Common clean N | Ref solve | Arm solve | Ref Wall/s | Arm Wall/s | Ref J/s | Arm J/s | Δ Wall [95% CI] | Δ J [95% CI] | McNemar b/c (p) |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    for k, c in summary['comparisons'].items():
        lines.append(f"| {k} | {c['common_clean_tasks']} | {c['ref_success_rate']:.1%} | {c['arm_success_rate']:.1%} | {c['ref_wall_s_per_solved']} | {c['arm_wall_s_per_solved']} | {c['ref_j_per_solved']} | {c['arm_j_per_solved']} | {c['delta_wall_s_paired_mean']} {c['delta_wall_ci95']} | {c['delta_joules_paired_mean']} {c['delta_joules_ci95']} | {c['mcnemar_b_ref_only']}/{c['mcnemar_c_arm_only']} (p={c['mcnemar_p']}) |")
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
    ap.add_argument('--wait-solo', action='store_true', help='wait for server /health live idle before each task')
    ap.add_argument('--max-retries', type=int, default=0, help='extra retries for tasks flagged as contaminated by concurrent clients')
    ap.add_argument('--contam-poll', type=float, default=0.5)
    args = ap.parse_args()

    opts = dict(thinking=args.thinking, reasoning_effort=args.reasoning_effort, max_tokens=args.max_tokens,
                native=args.native, cache_prompt=args.cache_prompt, timeout=args.timeout,
                contam_check=(args.wait_solo or args.max_retries > 0), contam_poll=args.contam_poll)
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

    scenario_label = f'C{args.concurrency} {"DSpark" if not args.native else "native"} thinking-{args.thinking}'
    out_rows = []
    with open(args.out, 'w') as out_f:
        if args.concurrency == 1:
            # Rotating quartets: Q slices of the task list, cycling model order each slice
            qn = max(1, min(args.quartets, len(panel)))
            chunks = [panel[i::qn] for i in range(qn)]
            for q in range(qn):
                order = [models[(i + q) % len(models)] for i in range(len(models))]
                for m in order:
                    for t in chunks[q]:
                        for attempt in range(args.max_retries + 1):
                            if args.wait_solo:
                                wait_solo(args.url)
                            ds0 = diskstats_nvme()
                            ts_epoch = time.time()
                            r = solve_one_measured(args.url, m, t, opts)
                            ds1 = diskstats_nvme()
                            is_final = (attempt == args.max_retries) or (not r.get('contaminated', False))
                            r.update(
                                scenario='C1',
                                model=m,
                                profile=m,
                                attempt=attempt,
                                final_attempt=is_final,
                                params_sha256=hashlib.sha256(json.dumps(opts, sort_keys=True).encode()).hexdigest(),
                                start_epoch=round(ts_epoch, 3),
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
                            print(f"q{q} {m[-22:]:22s} {t['id']:12s} att={attempt} ok={int(r['success'])} contam={int(bool(r.get('contaminated')))} wall={r['wall_s']:.1f}s tok={r['completion_tokens']} fin={r['finish']} J={r['pair_joules']} ttft_ms={r['ttft_ms']}", flush=True)
                            out_rows.append(r)
                            if is_final:
                                break
                        # Incremental summary refreshed after every completed task (final attempts so far)
                        finals = [x for x in out_rows if x.get('final_attempt')]
                        cur_sum = summarize_rows(finals, idle_pair_w)
                        json.dump(cur_sum, open(args.out + '.summary.json', 'w'), indent=2)
                        if args.summary and args.summary.endswith('.md'):
                            write_markdown_summary(args.summary, cur_sum, dict(
                                url=args.url, thinking=args.thinking, reasoning_effort=args.reasoning_effort,
                                draft=not args.native, max_tokens=args.max_tokens, cache_prompt=args.cache_prompt,
                                idle_pair_W=round(idle_pair_w, 2) if idle_pair_w else None, scenario_label=scenario_label + ' (in progress)'))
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
                    for r in batch:
                        r.update(
                            scenario=f'C{c}',
                            profile=m,
                            task_id=r['task_id'],
                            model=m,
                            pair_joules=None,
                            batch_joules=(n4 + n3) if (n4 is not None and n3 is not None) else None,
                            thinking=args.thinking,
                        )
                        out_f.write(json.dumps(r) + '\n')
                    print(f'C{c} {m}: batch {b0}..{b0+len(batch)} wall={batch_wall:.1f}s J={(n4+n3) if (n4 is not None and n3 is not None) else None}', flush=True)

    final_only = [x for x in out_rows if x.get('final_attempt')]
    summary = summarize_rows(final_only, idle_pair_w) if args.concurrency == 1 else {'note': 'batch mode rows written'}
    meta = dict(url=args.url, thinking=args.thinking, reasoning_effort=args.reasoning_effort,
                draft=not args.native, max_tokens=args.max_tokens, cache_prompt=args.cache_prompt,
                idle_pair_W=round(idle_pair_w, 2) if idle_pair_w else None, scenario_label=scenario_label)
    summary['meta'] = meta
    json.dump(summary, open(args.out + '.summary.json', 'w'), indent=2)
    if args.summary and args.summary.endswith('.md'):
        write_markdown_summary(args.summary, summary, meta)
    print('SUMMARY:', json.dumps(summary.get('on_global_common_clean_set', summary)), flush=True)


if __name__ == '__main__':
    main()
