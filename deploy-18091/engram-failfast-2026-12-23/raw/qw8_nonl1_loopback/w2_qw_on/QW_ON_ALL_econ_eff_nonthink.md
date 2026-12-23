# M1 econ_eval summary — C1 DSpark thinking-off

- URL: `http://127.0.0.1:18143`
- Thinking: `off` (reasoning_effort=75), draft=True
- max_tokens=2048, cache_prompt=False, mean idle pair GPU W=32.69
- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.

## Per-profile results

| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean TTFT ms | Mean tokens | SSD flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41-1214-loom-ab-efficient` | 20/24 | 83.3% | 0.0% | 2.5 | 635.3 | 553.5 | 229.8 | 155.8 | 7 |

## Paired comparisons (positive delta = reference is slower/more joules; i.e. positive favors second-named arm)

| Comparison | Common | Δ Wall s (ref − arm) [95% CI] | Δ J (ref − arm) [95% CI] | McNemar b/c (p) |
|---|---:|---|---|---|
