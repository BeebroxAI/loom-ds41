# M1 econ_eval summary — C1 DSpark thinking-on

- URL: `http://127.0.0.1:18143`
- Thinking: `on` (reasoning_effort=100), draft=True
- max_tokens=16384, cache_prompt=False, mean idle pair GPU W=26.57
- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.

## Per-profile results

| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean TTFT ms | Mean tokens | SSD flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41-1214-loom-ab` | 13/16 | 81.2% | 0.0% | 15.31 | 3980.3 | 3573.6 | 340.2 | 781.8 | 5 |
| `dsv41-1214-loom-ab-looped` | 10/16 | 62.5% | 12.5% | 101.38 | 26320.5 | 23626.3 | 333.4 | 3320.8 | 12 |

## Paired comparisons (positive delta = reference is slower/more joules; i.e. positive favors second-named arm)

| Comparison | Common | Δ Wall s (ref − arm) [95% CI] | Δ J (ref − arm) [95% CI] | McNemar b/c (p) |
|---|---:|---|---|---|
| dsv41-1214-loom-ab-looped vs dsv41-1214-loom-ab | 16 | -50.928 (-101.5334, -8.7473) | -13216.3 (-26404.8888, -2238.2612) | 4/1 (p=0.375) |
