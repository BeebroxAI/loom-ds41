"""Send the same plain-text task on stdin to either 1214 arm. One JSON result per invocation."""
import argparse
import hashlib
import json
import sys
import time
import urllib.request


MODELS = {'18089': 'dsv41-1214-loom', '18091': 'dsv41-1214-loom-ab'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', choices=MODELS)
    parser.add_argument('--native', action='store_true', help='disable DSpark')
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('--efficient', action='store_true', help='use the single-pass TinyERC1 control on 18091')
    profile.add_argument('--max-depth', action='store_true', help='use the two-pass Loop model on 18091')
    parser.add_argument('--tokens', type=int, default=256)
    args = parser.parse_args()
    if (args.efficient or args.max_depth) and args.port != '18091':
        parser.error('--efficient and --max-depth are only available on the comparison service')
    prompt = sys.stdin.read()
    if not prompt.strip() or not 1 <= args.tokens <= 32768:
        parser.error('Supply a task on stdin and a token limit from 1 to 32768')
    model = MODELS[args.port]
    if args.efficient:
        model += '-efficient'
    elif args.max_depth:
        model += '-max'
    url = f'http://192.168.88.240:{args.port}/v1'
    with urllib.request.urlopen(url + '/models', timeout=5) as response:
        if model not in {row['id'] for row in json.load(response)['data']}:
            raise SystemExit('Wrong model on this port')
    task = dict(messages=[dict(role='user', content=prompt)], temperature=0, seed=471,
                max_tokens=args.tokens, draft=not args.native, return_token_ids=True,
                chat_template_kwargs=dict(thinking=False, enable_thinking=False),
                stream=True, stream_options=dict(include_usage=True))
    body = json.dumps(dict(model=model, **task)).encode()
    request = urllib.request.Request(url + '/chat/completions', body, {'Content-Type': 'application/json'})
    start = time.monotonic()
    first = None
    parts = []
    metadata = {}
    finish = None
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            if line[5:].strip() == b'[DONE]':
                break
            event = json.loads(line[5:])
            if 'error' in event or event.get('model', model) != model:
                raise SystemExit(event.get('error', 'Wrong model returned'))
            for choice in event['choices']:
                piece = choice.get('delta', {}).get('content')
                if piece:
                    first = first or time.monotonic()
                    parts.append(piece)
                finish = choice.get('finish_reason') or finish
            for key in ('tensorfold', 'usage', 'speculative'):
                if event.get(key):
                    metadata[key] = event[key]
        else:
            raise SystemExit('Incomplete stream')
    end = time.monotonic()
    tf, usage = metadata['tensorfold'], metadata['usage']
    count = usage['completion_tokens']
    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
    if not first or count != len(tf['token_ids']) or tf['drafts'] != task['draft'] or tf['enable_thinking']:
        raise SystemExit('Response or effective settings differ from the requested trial')
    print(json.dumps(dict(model=model, port=args.port, draft=tf['drafts'], finish=finish,
                          task_sha256=hashlib.sha256(json.dumps(task).encode()).hexdigest(),
                          prompt_tokens=usage['prompt_tokens'], cached_tokens=cached, generated=count,
                          ttft_ms=1000 * (first - start), elapsed_s=end - start,
                          prefill_tps=(usage['prompt_tokens'] - cached) / tf['prefill_seconds'] if tf['prefill_seconds'] else None,
                          decode_tps=(count - 1) / (end - first) if count > 1 else None,
                          token_sha256=hashlib.sha256(json.dumps(tf['token_ids']).encode()).hexdigest(),
                          answer=''.join(parts)), ensure_ascii=False))


if __name__ == '__main__':
    main()
