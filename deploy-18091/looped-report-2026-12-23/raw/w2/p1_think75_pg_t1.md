# M1 econ_eval summary — C1 DSpark thinking-on

- URL: `http://127.0.0.1:18143`
- Thinking: `on` (reasoning_effort=75), draft=True
- max_tokens=8192, cache_prompt=False, mean idle pair GPU W=30.29
- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.

## Per-profile results

| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean TTFT ms | Mean tokens | SSD flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41-1214-loom-ab` | 45/48 | 93.8% | 0.0% | 3.03 | 778.3 | 686.6 | 300.2 | 187.5 | 7 |
| `dsv41-1214-loom-ab-looped` | 42/48 | 87.5% | 0.0% | 13.54 | 3517.2 | 3107.1 | 299.8 | 499.6 | 10 |

## Paired comparisons (positive delta = reference is slower/more joules; i.e. positive favors second-named arm)

| Comparison | Common | Δ Wall s (ref − arm) [95% CI] | Δ J (ref − arm) [95% CI] | McNemar b/c (p) |
|---|---:|---|---|---|
| dsv41-1214-loom-ab-looped vs dsv41-1214-loom-ab | 48 | -9.008 (-15.1508, -4.0024) | -2347.9 (-3942.8919, -1045.3681) | 3/0 (p=0.25) |
