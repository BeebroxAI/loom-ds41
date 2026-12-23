#!/usr/bin/env python3
"""Post-run analysis of Stage A econ_eval JSONL (pre-registered plan §8.5 endpoints on common clean tasks)."""
import collections
import json
import math
import statistics as st
import sys


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def boot_ratio(rows_a, rows_b, key_num, n=10000, seed=99):
    """Paired bootstrap CI of ratio: sum(num_b)/sum(success_b) vs ref ratio, or simple ratio diff.

    Returns (ref_ratio, arm_ratio, rel_delta_pct, rel_ci95_pct, diff_ci95).
    """
    import random
    rnd = random.Random(seed)
    idxs = list(range(len(rows_a)))

    def js_solved(rs):
        s = sum(1 for r in rs if r['success'])
        return (sum(r[key_num] for r in rs) / s) if s else float('nan')

    a0, b0 = js_solved(rows_a), js_solved(rows_b)
    rel_d = (b0 / a0 - 1.0) * 100.0 if (a0 == a0 and b0 == b0 and a0) else None
    diffs, rels = [], []
    for _ in range(n):
        ii = [rnd.choice(idxs) for _ in idxs]
        sa = js_solved([rows_a[i] for i in ii])
        sb = js_solved([rows_b[i] for i in ii])
        if sa == sa and sb == sb and sa:
            diffs.append(sb - sa)
            rels.append((sb / sa - 1.0) * 100.0)
    diffs.sort(); rels.sort()
    def q(v, p): return round(v[int(p * (len(v)-1))], 3) if v else None
    return a0, b0, (round(rel_d, 2) if rel_d is not None else None), (q(rels, 0.025), q(rels, 0.975)), (q(diffs, 0.025), q(diffs, 0.975))


def rate_ci(diff_samples, n=10000, seed=7):
    import random
    rnd = random.Random(seed)
    L = len(diff_samples)
    if L == 0:
        return (None, None)
    vals = []
    for _ in range(n):
        s = sum(diff_samples[rnd.randrange(L)] for _ in range(L)) / L
        vals.append(s)
    vals.sort()
    return (round(vals[int(0.025*(n-1))], 4), round(vals[int(0.975*(n-1))], 4))


def main(path):
    all_rows = [json.loads(l) for l in open(path)]
    finals = [r for r in all_rows if r.get('final_attempt')]
    print(f'Total attempts={len(all_rows)}, final tasks rows={len(finals)}')
    models = []
    for r in finals:
        if r['model'] not in models:
            models.append(r['model'])
    by = collections.defaultdict(dict)
    contam_final = collections.Counter()
    retries = collections.Counter()
    for r in all_rows:
        if r.get('attempt', 0) > 0:
            retries[r['model']] += 1
    for r in finals:
        by[r['model']][r['task_id']] = r
        if r.get('contaminated'):
            contam_final[r['model']] += 1

    # Global common clean set across ALL arms (primary apples-to-apples table)
    common_all = sorted(set.intersection(*(set(by[m]) for m in models)))
    clean_all = [t for t in common_all if all(not by[m][t].get('contaminated') and not by[m][t].get('error') for m in models)]
    print(f'\nGlobal common clean set N = {len(clean_all)} / {len(common_all)} attempted on all arms')
    for m in models:
        rs = [by[m][t] for t in clean_all]
        n = len(rs); s = sum(1 for r in rs if r['success'])
        W = sum(r['wall_s'] for r in rs)
        J = sum(r['pair_joules'] or 0 for r in rs)
        caps = sum(1 for r in rs if r.get('cap_hit'))
        j_have = sum(1 for r in rs if r['pair_joules'] is not None)
        print(f"  {m:32s} solve={s}/{n} ({s/n*100 if n else 0:.1f}%) cap={caps} Wall/s={W/s if s else 0:.3f} J/s={(J/s if s and j_have==n else None)} J_have={j_have} tok_mean={mean([r['completion_tokens'] or 0 for r in rs]):.1f}")

    # Per-arm all clean finals (each arm on its own uncontaminated tasks)
    print('\nPer-arm uncontaminated final attempts (arm-specific task sets — secondary view):')
    for m in models:
        rs = [r for r in by[m].values() if not r.get('contaminated') and not r.get('error')]
        n = len(rs); s = sum(1 for r in rs if r['success'])
        W = sum(r['wall_s'] for r in rs)
        J = sum(r['pair_joules'] or 0 for r in rs)
        j_have = sum(1 for r in rs if r['pair_joules'] is not None)
        print(f"  {m:32s} clean_N={n} (contam_final={contam_final[m]}, retried_rows={retries[m]}) solve={s} ({s/n*100 if n else 0:.1f}%) Wall/s={W/s if s else 0:.3f} J/s={(round(J/s,1) if s and j_have==n else None)}")

    # Key pre-registered comparisons on pairwise common clean sets
    pairs = [
        (models[1], models[0], 'TinyERC3 L2 vs Stock L1'),
        (models[2], models[0], 'L3 wide-t1 vs Stock L1'),
        (models[3], models[2], 'L4 recurrence vs L3 same-LoRA T=1'),
        (models[3], models[0], 'L4 vs Stock L1'),
    ]
    print('\nKey comparisons (pairwise common clean task sets):')
    for am, ref, label in pairs:
        if am not in by or ref not in by:
            continue
        ct = sorted(t for t in (set(by[am]) & set(by[ref]))
                    if not by[am][t].get('contaminated') and not by[ref][t].get('contaminated')
                    and not by[am][t].get('error') and not by[ref][t].get('error'))
        if not ct:
            continue
        ra = [by[am][t] for t in ct]
        rr = [by[ref][t] for t in ct]
        refW, armW, relW, ciW, _ = boot_ratio(rr, ra, 'wall_s')
        refJ, armJ, relJ, ciJ, _ = boot_ratio(rr, ra, 'pair_joules')
        sa = sum(r['success'] for r in ra); sr = sum(r['success'] for r in rr)
        diffs_rate = [(1.0 if x['success'] else 0.0) - (1.0 if y['success'] else 0.0) for x, y in zip(ra, rr)]
        b = sum(1 for x, y in zip(ra, rr) if y['success'] and not x['success'])  # ref solved, arm failed
        c = sum(1 for x, y in zip(ra, rr) if x['success'] and not y['success'])
        d_ci = rate_ci(diffs_rate)
        print(f"  {label} (N={len(ct)}): solve arm {sa} ({sa/len(ct):.1%}) vs ref {sr} ({sr/len(ct):.1%}) diff_pp={100*(sa-sr)/len(ct):+.2f} CI95={ [round(x*100,2) for x in d_ci] if d_ci[0] is not None else None } McNemar b(ref_only)={b} c(arm_only)={c} | Wall/s ref {refW:.3f} arm {armW:.3f} Δ%={relW} CI95%={ciW} | J/s ref {round(refJ,1) if refJ==refJ else None} arm {round(armJ,1) if armJ==armJ else None} Δ%={relJ} CI95%={ciJ}")

    # Quartets timing check (drift)
    print('\nPer-task wall time by order position (first 12 finals vs last 12 finals per arm, clean only):')
    ordered = sorted(finals, key=lambda r: r['start_epoch'])
    for m in models:
        mr = [r for r in ordered if r['model'] == m and r.get('final_attempt') and not r.get('contaminated')]
        if mr:
            print(f"  {m[-14:]:14s} first12 wall mean={mean([r['wall_s'] for r in mr[:12]]):.3f}s last12={mean([r['wall_s'] for r in mr[-12:]]):.3f}s")


if __name__ == '__main__':
    main(sys.argv[1])
