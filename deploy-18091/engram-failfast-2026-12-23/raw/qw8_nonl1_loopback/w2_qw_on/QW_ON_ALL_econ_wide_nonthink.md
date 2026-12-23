# M1 econ_eval summary — C1 DSpark thinking-off

- URL: `http://127.0.0.1:18143`
- Thinking: `off` (reasoning_effort=75), draft=True
- max_tokens=2048, cache_prompt=False, mean idle pair GPU W=30.26
- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.

## Per-profile results

| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean TTFT ms | Mean tokens | SSD flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41-1214-loom-ab-wide-t1` | 22/24 | 91.7% | 0.0% | 2.26 | 565.7 | 497.3 | 233.7 | 146.4 | 0 |

## Paired comparisons (positive delta = reference is slower/more joules; i.e. positive favors second-named arm)

| Comparison | Common | Δ Wall s (ref − arm) [95% CI] | Δ J (ref − arm) [95% CI] | McNemar b/c (p) |
|---|---:|---|---|---|
