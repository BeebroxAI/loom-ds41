#!/usr/bin/env python3
"""Comprehensive prefill + decode + concurrency profiling suite against loopback :18143."""
import argparse
import concurrent.futures as cf
import json
import statistics as st
import time
import urllib.request

URL = 'http://127.0.0.1:18143/v1/completions'
MODEL = 'dsv41-1214-loom-ab'


def send_completion(name, prompt_ids, max_tokens=8, draft=True, timeout=300):
    t0 = time.time()
    body = json.dumps({
        'model': MODEL,
        'prompt': prompt_ids,
        'max_tokens': max_tokens,
        'temperature': 0,
        'stream': True,
        'draft': draft,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={'Content-Type': 'application/json'})
    t_first = None
    t_end = t0
    tok_times = []
    ntok = 0
    usage = {}
    meta = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            t_end = time.time()
            for ch in ev.get('choices', []):
                txt = ch.get('text') or (ch.get('delta') or {}).get('text') or ''
                if txt:
                    ntok += 1
                    if t_first is None:
                        t_first = t_end
                    tok_times.append(t_end)
            if ev.get('usage'):
                usage = ev['usage']
            if isinstance(ev.get('tensorfold'), dict):
                meta = ev['tensorfold']
    pt = usage.get('prompt_tokens') or len(prompt_ids)
    cached = ((usage.get('prompt_tokens_details') or {}).get('cached_tokens')) or 0
    ttft = (t_first - t0) if t_first else (t_end - t0)
    pre_s = meta.get('prefill_seconds')
    dec_s = (meta.get('seconds') - meta['prefill_seconds']) if (meta.get('seconds') is not None and meta.get('prefill_seconds') is not None) else None
    itls = [b - a for a, b in zip(tok_times, tok_times[1:])] if len(tok_times) > 1 else []
    return {
        'name': name, 't_start': t0, 't_first': t0 + ttft, 't_end': t_end,
        'wall_s': round(t_end - t0, 4), 'ttft_s': round(ttft, 4),
        'prompt_tokens': pt, 'cached_tokens': cached,
        'ntok_events': ntok, 'completion_tokens': usage.get('completion_tokens') or meta.get('completion_tokens'),
        'prefill_s': pre_s, 'engine_total_s': meta.get('seconds'), 'decode_s': dec_s,
        'pre_tps_prefill_s': round(pt / pre_s, 1) if pre_s else None,
        'pre_tps_ttft': round(pt / ttft, 1) if ttft else None,
        'dec_tps': round(meta['tokens_per_second'], 2) if meta.get('tokens_per_second') else None,
        'itl_p50_ms': round(st.median(itls) * 1000, 2) if itls else None,
        'itl_p95_ms': round(sorted(itls)[int(0.95 * len(itls))] * 1000, 2) if itls else None,
        'tok_times': tok_times if max_tokens > 50 else [],
    }


def run_phase(tag, tlog):
    with open(tlog, 'a') as f:
        f.write(json.dumps({'mark': tag, 't': time.time()}) + '\n')
    print(f'[{time.strftime("%H:%M:%S")}] MARK {tag}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--base', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--decode-only', action='store_true')
    args = ap.parse_args()

    D = json.load(open('/home/cylon_halo4_ai/loom/sched-20261220/m1/pf_prompts32.json'))['prompts']
    P = D[args.base:args.base + 16]
    tlog = args.out + '.timeline.jsonl'
    open(tlog, 'w').close()
    res = {'tag': args.tag, 'prefill': [], 'decode': [], 'c4': [], 'c4_nodraft': None, 'conc': {}}

    def save():
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=2)

    if not args.decode_only:
        cold_specs = [(2048, 0, 3), (8192, 3, 3), (32768, 6, 3), (65536, 9, 4 if args.full else 3)]
        for size, base_i, n in cold_specs:
            for k in range(n):
                pi = base_i + k
                run_phase(f'cold_{size}_{k}', tlog)
                r = send_completion(f'cold_{size}_{k}', P[pi][:size], max_tokens=8, draft=True)
                r['size'] = size
                res['prefill'].append(r)
                print(f"  COLD {size:6d} pi={pi:2d}: cached={r['cached_tokens']} pre_s={r['prefill_s']} pre_tps={r['pre_tps_prefill_s']} ttft={r['ttft_s']:.3f}s ttft_tps={r['pre_tps_ttft']}", flush=True)
                save()

    if args.full or args.decode_only:
        run_phase('decode_c1_dspark', tlog)
        r = send_completion('dec_c1_dspark_2k', P[14][:2048], max_tokens=384, draft=True)
        res['decode'].append(r)
        print(f"  DEC C1 dspark 2K: dec_tps={r['dec_tps']} itl_p50={r['itl_p50_ms']} itl_p95={r['itl_p95_ms']}", flush=True)
        save()

        run_phase('decode_c1_nodraft', tlog)
        r = send_completion('dec_c1_nodraft_2k', P[14][8192:10240], max_tokens=256, draft=False)
        res['decode'].append(r)
        print(f"  DEC C1 nodraft 2K: dec_tps={r['dec_tps']} itl_p50={r['itl_p50_ms']} itl_p95={r['itl_p95_ms']}", flush=True)
        save()

        if not args.decode_only:
            run_phase('decode_c1_64k_ctx', tlog)
            r = send_completion('dec_c1_dspark_64k_ctx', P[12], max_tokens=256, draft=True)
            r['context_cached_expected'] = True
            res['decode'].append(r)
            print(f"  DEC C1 dspark 64K ctx: cached={r['cached_tokens']} dec_tps={r['dec_tps']} itl_p50={r['itl_p50_ms']} itl_p95={r['itl_p95_ms']}", flush=True)
            save()

        run_phase('decode_c4_dspark', tlog)
        c4_prompts = [P[15][:2048], P[15][8192:10240], P[0][8192:10240], P[1][8192:10240]]
        t_c4 = time.time()
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(send_completion, f'c4_{i}', p, 320, True) for i, p in enumerate(c4_prompts)]
            c4_res = [f.result() for f in futs]
        c4_wall = time.time() - t_c4
        tot_tok = sum((x['completion_tokens'] or x['ntok_events']) for x in c4_res)
        run_phase('decode_c4_done', tlog)
        res['c4'] = {'wall_s': round(c4_wall, 3), 'total_tokens': tot_tok, 'agg_tps': round(tot_tok / c4_wall, 2), 'agg_dec_tps_server_sum': round(sum(x['dec_tps'] or 0 for x in c4_res), 2), 'per_stream_dec_tps': [x['dec_tps'] for x in c4_res], 'streams': [{k: v for k, v in x.items() if k != 'tok_times'} for x in c4_res]}
        print(f"  DEC C4: wall={c4_wall:.2f}s agg_tps={round(tot_tok/c4_wall,2)} per_stream={[round((x['completion_tokens'] or x['ntok_events'])/x['wall_s'],1) for x in c4_res]} chunk_p95={[x['itl_p95_ms'] for x in c4_res]}", flush=True)
        save()

        run_phase('decode_c4_nodraft', tlog)
        c4nd_prompts = [P[15][32768:34816], P[15][34816:36864], P[0][32768:34816], P[1][32768:34816]]
        t_c4n = time.time()
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(send_completion, f'c4nd_{i}', p, 256, False) for i, p in enumerate(c4nd_prompts)]
            c4nd_res = [f.result() for f in futs]
        c4n_wall = time.time() - t_c4n
        res['c4_nodraft'] = {
            'wall_s': round(c4n_wall, 3),
            'agg_dec_tps_server_sum': round(sum(x['dec_tps'] or 0 for x in c4nd_res), 2),
            'per_stream_dec_tps': [x['dec_tps'] for x in c4nd_res],
            'per_stream_itl_p50_ms': [x['itl_p50_ms'] for x in c4nd_res],
        }
        print(f"  DEC C4 nodraft: per_stream dec_tps={res['c4_nodraft']['per_stream_dec_tps']} sum={res['c4_nodraft']['agg_dec_tps_server_sum']} itl_p50={res['c4_nodraft']['per_stream_itl_p50_ms']}", flush=True)
        save()

    if args.full:
        run_phase('conc_start', tlog)
        t_conc0 = time.time()
        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            f1 = ex.submit(send_completion, 'conc_dec1', P[2][16384:18432], 3200, False, 300)
            f2 = ex.submit(send_completion, 'conc_dec2', P[3][16384:18432], 3200, False, 300)
            time.sleep(8.0)
            run_phase('conc_prefill_begin', tlog)
            pf_r = send_completion('conc_cold_64k', P[13], max_tokens=8, draft=True, timeout=240)
            run_phase('conc_prefill_end', tlog)
            dec1 = f1.result(timeout=300)
            dec2 = f2.result(timeout=300)
        run_phase('conc_done', tlog)

        pf_begin = pf_r['t_start']
        pf_end = pf_r['t_end']
        win_stats = {}
        for nm, d in [('dec1', dec1), ('dec2', dec2)]:
            ts = d['tok_times']
            def itls_in(a, b):
                return [b_ - a_ for a_, b_ in zip(ts, ts[1:]) if a_ >= a and b_ <= b]
            def medp95(it):
                if not it:
                    return None
                it_s = sorted(it)
                return [round(st.median(it) * 1000, 2), round(it_s[int(0.95 * len(it))] * 1000, 2), round(it_s[int(0.99 * len(it))] * 1000, 2)]
            post_span = 8.0
            win_stats[nm] = {
                'tps_pre': round(sum(1 for t in ts if t_conc0 <= t <= pf_begin) / (pf_begin - t_conc0), 2),
                'tps_dur': round(sum(1 for t in ts if pf_begin <= t <= pf_end) / max(0.01, pf_end - pf_begin), 2),
                'tps_post8s': round(sum(1 for t in ts if pf_end <= t <= pf_end + post_span) / post_span, 2),
                'itl_p50_p95_p99_pre_ms': medp95(itls_in(t_conc0, pf_begin)),
                'itl_p50_p95_p99_dur_ms': medp95(itls_in(pf_begin, pf_end)),
                'itl_p50_p95_p99_post8s_ms': medp95(itls_in(pf_end, pf_end + post_span)),
            }
        run_phase('c2_dspark_solo_start', tlog)
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            fd1 = ex.submit(send_completion, 'c2_ds_1', P[5][16384:18432], 160, True, 120)
            fd2 = ex.submit(send_completion, 'c2_ds_2', P[6][16384:18432], 160, True, 120)
            ds_solo = [fd1.result(), fd2.result()]
        run_phase('c2_dspark_solo_end', tlog)

        res['conc'] = {
            'prefill_cold_64k': {k: v for k, v in pf_r.items() if k != 'tok_times'},
            'decode_streams': [{k: v for k, v in d.items() if k != 'tok_times'} for d in (dec1, dec2)],
            'windows': win_stats,
            'c2_dspark_solo': [{'dec_tps': x['dec_tps'], 'itl_chunk_p50': x['itl_p50_ms'], 'itl_chunk_p95': x['itl_p95_ms']} for x in ds_solo],
        }
        print(f"  CONC cold 64K prefill during C2 decode: ttft={pf_r['ttft_s']}s pre_tps(pf_s)={pf_r['pre_tps_prefill_s']} cached={pf_r['cached_tokens']}", flush=True)
        for k, v in win_stats.items():
            print(f"  CONC {k}: tps pre={v['tps_pre']} dur={v['tps_dur']} post8s={v['tps_post8s']}; itl p50/p95/p99 pre={v['itl_p50_p95_p99_pre_ms']} dur={v['itl_p50_p95_p99_dur_ms']}", flush=True)
        save()


if __name__ == '__main__':
    main()
