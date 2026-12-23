# M1 econ_eval summary — C1 DSpark thinking-off

- URL: `http://127.0.0.1:18143`
- Thinking: `off` (reasoning_effort=75), draft=True
- max_tokens=2048, cache_prompt=False, mean idle pair GPU W=27.99
- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.

## Per-profile results

| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean TTFT ms | Mean tokens | SSD flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41-1214-loom-ab` | 20/24 | 83.3% | 0.0% | 2.34 | 601.9 | 536.4 | 208.8 | 159.5 | 0 |
| `dsv41-1214-loom-ab-looped` | 20/24 | 83.3% | 0.0% | 2.34 | 612.6 | 547.0 | 209.6 | 159.5 | 0 |

## Paired comparisons (positive delta = reference is slower/more joules; i.e. positive favors second-named arm)

| Comparison | Common | Δ Wall s (ref − arm) [95% CI] | Δ J (ref − arm) [95% CI] | McNemar b/c (p) |
|---|---:|---|---|---|
| dsv41-1214-loom-ab-looped vs dsv41-1214-loom-ab | 24 | -0.003 (-0.0164, 0.0077) | -8.9 (-25.555, 3.7371) | 0/0 (p=1.0) |
