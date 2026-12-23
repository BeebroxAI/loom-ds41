# M1 econ_eval summary — C1 DSpark thinking-on

- URL: `http://127.0.0.1:18143`
- Thinking: `on` (reasoning_effort=75), draft=True
- max_tokens=8192, cache_prompt=False, mean idle pair GPU W=28.51
- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.

## Per-profile results

| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean TTFT ms | Mean tokens | SSD flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41-1214-loom-ab` | 34/48 | 70.8% | 0.0% | 3.02 | 777.2 | 691.2 | 304.3 | 139.5 | 1 |
| `dsv41-1214-loom-ab-looped` | 38/48 | 79.2% | 0.0% | 3.67 | 723.3 | 618.7 | 310.3 | 143.7 | 2 |

## Paired comparisons (positive delta = reference is slower/more joules; i.e. positive favors second-named arm)

| Comparison | Common | Δ Wall s (ref − arm) [95% CI] | Δ J (ref − arm) [95% CI] | McNemar b/c (p) |
|---|---:|---|---|---|
| dsv41-1214-loom-ab-looped vs dsv41-1214-loom-ab | 48 | -0.766 (-2.239, 0.1866) | 26.3 (-76.9331, 168.3697) | 1/5 (p=0.2188) |
