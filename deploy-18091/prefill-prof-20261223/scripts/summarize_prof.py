import json, sys
d = json.load(open(sys.argv[1]))
for name, r in d["results"].items():
    print(f"=== {name}  j_done_delta={r.get('journal_done_total_delta_during_phase')} ===")
    tel = r.get('telemetry', {})
    for k, v in tel.items():
        if k == 'samples':
            print(f"  telemetry samples={v}")
        else:
            print(f"  {k}: mean={v.get('mean')} p50={v.get('p50')} p95={v.get('p95')} max={v.get('max')}")
    def show_run(label, x):
        cache = x.get('timings', {}).get('cache_n')
        pn = x.get('timings', {}).get('prompt_n')
        print(f"  {label}: tps={x['predicted_per_s']} wall_tps={x['post_first_wall_tps']} ttft={x['ttft_s']}s gaps(p50/p95/max)={x['gap_p50_ms']}/{x['gap_p95_ms']}/{x['gap_max_ms']}ms draft={x['draft_n_accepted']}/{x['draft_n']} ({x['draft_acc_pct']}%) cache_n={cache} prompt_n={pn} pred_ms={x['predicted_ms']}")
    if 'runs' in r:
        for i, x in enumerate(r['runs']):
            show_run(f"run{i}", x)
    if 'loads' in r:
        for i, x in enumerate(r['loads']):
            print(f"  load{i}: tps={x['timings'].get('prompt_per_second')} wall={x['wall_s']}")
        for t, batch in enumerate(r.get('turn_rounds', [])):
            print(f"  -- turn round {t} --")
            for i, x in enumerate(batch):
                show_run(f"u{i}", x)
    if 'turns' in r:
        x = r['load_100k']
        print(f"  100K load: prompt_ms={x['timings'].get('prompt_ms')} prompt_n={x['timings'].get('prompt_n')} tps={x['timings'].get('prompt_per_second')} wall={x['wall_s']}")
        for i, x in enumerate(r['turns']):
            show_run(f"turn{i}", x)
    if 'cold_prefill' in r or '65536' in r:
        for L in ('8192', '65536'):
            for i, x in enumerate(r.get(L, [])):
                print(f"  prefill {L} run{i}: cold_tps={x.get('cold_prefill_tps_engine')} prompt_n={x.get('uncached_prompt_tokens')} cache_n={x['timings'].get('cache_n')} prompt_ms={x['timings'].get('prompt_ms')} wall={x['wall_s']}")
    if 'concurrent_decode' in r:
        print("  --- concurrent decode during prefill ---")
        show_run('decode', r['concurrent_decode'])
        x = r['concurrent_prefill']
        print(f"  concurrent 64K prefill: cold_tps={x.get('cold_prefill_tps_engine')} prompt_ms={x['timings'].get('prompt_ms')} wall={x['wall_s']}")
