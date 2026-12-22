"""Compare 18091 models on identical natural-stop tasks. Print one JSON ledger.

Default: each model alone, DSpark on. --mixed runs two simultaneous streams
(one per model), charging energy and batch wall time only to the pair. Power is
sampled over SSH using each node's amdgpu hwmon, not measured at the wall.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from statistics import median
import threading
import time
import urllib.request

from economics_panel import PANEL, Task
from economics_power import measure, pair_joules
from trial import MODELS


URL = 'http://192.168.88.240:18091/v1'
STOCK = MODELS['18091']
WARMUP = Task('warmup', 'Return the first eight positive even numbers as an array.', list(range(2, 17, 2)))


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def request(model, task, number, draft, tokens, origin):
    prompt = task.prompt()
    if number > 1:
        prompt = f'Attempt {number}: the previous result failed validation. Recheck the constraints.\n{prompt}'
    params = dict(messages=[dict(role='user', content=prompt)], temperature=0, seed=471,
                  max_tokens=tokens, draft=draft, return_token_ids=True,
                  chat_template_kwargs=dict(thinking=False, enable_thinking=False),
                  stream=True, stream_options=dict(include_usage=True))
    body = json.dumps(dict(model=model, **params)).encode()
    post = urllib.request.Request(URL + '/chat/completions', body, {'Content-Type': 'application/json'})
    row = dict(model=model, task=task.name, attempt=number, task_sha256=digest(params),
               draft=draft, finish=None, ttft_ms=None, success=False, error=None)
    parts, metadata = [], {}
    first = None
    start = time.monotonic()
    row['start_s'] = start - origin
    try:
        with urllib.request.urlopen(post, timeout=600) as response:
            for line in response:
                if not line.startswith(b'data:'):
                    continue
                if line[5:].strip() == b'[DONE]':
                    break
                event = json.loads(line[5:])
                if 'error' in event:
                    raise ValueError(event['error'])
                if event['model'] != model:
                    raise ValueError(f"wrong model returned: {event['model']}")
                for choice in event['choices']:
                    piece = choice.get('delta', {}).get('content')
                    if piece:
                        if first is None:
                            first = time.monotonic()
                            row['ttft_ms'] = 1000 * (first - start)
                        parts.append(piece)
                    if choice.get('finish_reason'):
                        row['finish'] = choice['finish_reason']
                for key in ('tensorfold', 'usage', 'speculative'):
                    if event.get(key):
                        metadata[key] = event[key]
            else:
                raise ValueError('incomplete stream')
        end = time.monotonic()
        tf, usage = metadata['tensorfold'], metadata['usage']
        count, ids = usage['completion_tokens'], tf['token_ids']
        cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
        if count != len(ids) or tf['drafts'] is not draft or tf['enable_thinking'] is not False:
            raise ValueError('token count or effective settings differ from requested trial')
        if row['finish'] is None:
            raise ValueError('missing finish reason')
        prefill = tf['prefill_seconds']
        row.update(generated=count, prompt_tokens=usage['prompt_tokens'], cached_tokens=cached,
                   token_sha256=digest(ids), speculative=metadata.get('speculative'),
                   prefill_tps=(usage['prompt_tokens'] - cached) / prefill if prefill else None,
                   decode_tps=(count - 1) / (end - first) if count > 1 and first is not None else None)
    except (OSError, HTTPException, ValueError, TypeError, KeyError) as exc:
        end = time.monotonic()
        row['error'] = str(exc)
    row['elapsed_s'] = end - start
    row['answer'] = ''.join(parts)
    row['success'] = not row['error'] and row['finish'] == 'stop' and task.matches(row['answer'])
    return row


def solve(model, task, args, origin, barrier):
    rows = []
    barrier.wait()
    for number in range(1, args.attempts + 1):
        row = request(model, task, number, not args.native, args.tokens, origin)
        rows.append(row)
        if row['success']:
            break
    return rows


def accounting(rows):
    # Each (model, task) is solved at most once. All tries, including failures,
    # cost time and tokens. Missing usage makes token costs unknown, not zero.
    tasks = sum(r['attempt'] == 1 for r in rows)
    solved = sum(r['success'] for r in rows)
    first = sum(r['success'] and r['attempt'] == 1 for r in rows)
    ttft = [r['ttft_ms'] for r in rows if r['ttft_ms'] is not None]
    errors = sum(r['error'] is not None for r in rows)
    totals = {k: None if errors else sum(r[k] for r in rows)
              for k in ('generated', 'prompt_tokens', 'cached_tokens')}
    return dict(tasks=tasks, successes=solved, first_try_successes=first,
                success_rate=solved / tasks, attempts=len(rows), errors=errors,
                attempts_per_success=len(rows) / solved if solved else None,
                median_ttft_ms=median(ttft) if ttft else None,
                request_seconds=sum(r['elapsed_s'] for r in rows), **totals,
                generated_per_success=totals['generated'] / solved if solved and not errors else None)


def economics(rows, duration, joules):
    stats = accounting(rows)
    solved = stats['successes']
    stats.update(elapsed_s=duration, joules=joules,
                 seconds_per_success=duration / solved if solved else None,
                 joules_per_success=joules / solved if solved and joules is not None else None)
    return stats


def run(models, args):
    tasks = PANEL[:args.limit]
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        def batch(origin):
            rows = []
            for i in range(len(tasks)):
                barrier = threading.Barrier(len(models))
                # Rotate by one task to avoid identical simultaneous prompts. Every
                # stream still sees the entire panel with the same retry policy.
                jobs = [pool.submit(solve, model, tasks[(i + j) % len(tasks)], args, origin, barrier)
                        for j, model in enumerate(models)]
                for job in jobs:
                    rows.extend(job.result())
            return rows

        warm = [pool.submit(request, model, WARMUP, 1, not args.native, args.tokens, time.monotonic())
                for model in models]
        warmup = [job.result() for job in warm]
        for row in warmup:
            if row['error']:
                raise SystemExit(f"Warm-up failed for {row['model']}: {row['error']}")
        rows, duration, nodes = measure(batch)
    result = dict(models=models, warmup=warmup, attempts=rows, power=nodes,
                  summary=economics(rows, duration, pair_joules(nodes)))
    if len(models) == 2:
        result['per_model'] = {m: accounting([r for r in rows if r['model'] == m]) for m in models}
        # Request overlap, not evidence that the GPU executed both models at once.
        first = [r for r in rows if r['attempt'] == 1]
        result['first_attempt_overlap_s'] = [
            max(0, min(r['start_s'] + r['elapsed_s'] for r in pair) - max(r['start_s'] for r in pair))
            for pair in zip(first[::2], first[1::2])]
    return result


def compare(runs, models):
    """Paired serial arms only. Mixed wall time and energy cannot be split by model."""
    pairs = []
    for i in range(0, len(runs), len(models)):
        arms = {r['models'][0]: r for r in runs[i:i + len(models)]}
        base = arms[models[0]]
        for model in models[1:]:
            candidate = arms[model]
            old, new = base['summary'], candidate['summary']
            if old['errors'] or new['errors']:
                continue
            gain = new['successes'] - old['successes']
            seconds = new['elapsed_s'] - old['elapsed_s']
            energy = None if None in (old['joules'], new['joules']) else new['joules'] - old['joules']
            pairs.append(dict(repetition=base['repetition'], baseline=models[0], candidate=model,
                              extra_successes=gain, delta_seconds=seconds, delta_joules=energy,
                              delta_generated=new['generated'] - old['generated'],
                              seconds_per_extra_success=seconds / gain if gain > 0 else None,
                              joules_per_extra_success=energy / gain if gain > 0 and energy is not None else None))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', help='advertised ID; repeat for comparison (default: stock and efficient)')
    parser.add_argument('--native', action='store_true', help='disable DSpark')
    parser.add_argument('--mixed', action='store_true', help='run two different models concurrently instead of serially')
    parser.add_argument('--tokens', type=int, default=256, help='safety cap; length finishes never pass')
    parser.add_argument('--limit', type=int, default=len(PANEL), help=f'first N of {len(PANEL)} tasks per model')
    parser.add_argument('--attempts', type=int, default=1, help='maximum tries per task, stopping on first success')
    parser.add_argument('--repeats', type=int, default=1, help='repeat the panel, reversing model order on alternate runs')
    args = parser.parse_args()
    models = args.model or [STOCK, STOCK + '-efficient']
    if len(set(models)) != len(models) or (args.mixed and len(models) != 2):
        parser.error('use distinct model IDs; --mixed requires exactly two')
    if not 1 <= args.tokens <= 32768 or not 1 <= args.limit <= len(PANEL) or min(args.attempts, args.repeats) < 1:
        parser.error(f'tokens must be 1..32768, limit 1..{len(PANEL)}, attempts and repeats positive')
    with urllib.request.urlopen(URL + '/models', timeout=5) as response:
        advertised = {row['id'] for row in json.load(response)['data']}
    for model in models:
        if model not in advertised or model.endswith('-deep'):
            parser.error(f'unavailable model: {model}')
    runs = []
    for rep in range(args.repeats):
        order = models[::-1] if rep % 2 else models
        for arm in ([order] if args.mixed else [[m] for m in order]):
            runs.append(dict(repetition=rep + 1, **run(arm, args)))
    print(json.dumps(dict(url=URL, draft=not args.native, max_tokens=args.tokens,
                          max_attempts=args.attempts, panel_sha256=digest(PANEL[:args.limit]),
                          power_scope='amdgpu hwmon, not wall; samples [seconds from batch start, watts]',
                          runs=runs, comparisons=[] if args.mixed else compare(runs, models))))
    if any(r['summary']['errors'] for r in runs):
        raise SystemExit('Incomplete or invalid responses; see attempts in the JSON ledger')


if __name__ == '__main__':
    main()
