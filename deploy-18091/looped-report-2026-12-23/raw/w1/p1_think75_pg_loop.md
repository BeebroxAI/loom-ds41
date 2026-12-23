# M1 econ_eval summary — C1 DSpark thinking-on

- URL: `http://127.0.0.1:18143`
- Thinking: `on` (reasoning_effort=75), draft=True
- max_tokens=8192, cache_prompt=False, mean idle pair GPU W=28.67
- Scope: amdgpu hwmon GPU PPT on strix4+strix3 (not AC wall power). Failed/unsolved tasks included in J/solved and Wall/solved numerators.

## Per-profile results

| Model | Solved / N | Solve rate | Cap-hit | Wall s / solved | GPU J / solved | Idle-sub J / solved | Mean TTFT ms | Mean tokens | SSD flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41-1214-loom-ab` | 45/48 | 93.8% | 0.0% | 3.03 | 776.7 | 689.9 | 301.6 | 187.5 | 3 |
| `dsv41-1214-loom-ab-efficient` | 45/48 | 93.8% | 0.0% | 2.8 | 723.3 | 643.1 | 306.0 | 169.4 | 2 |
| `dsv41-1214-loom-ab-wide-t1` | 46/48 | 95.8% | 0.0% | 2.55 | 654.9 | 581.9 | 312.1 | 153.8 | 3 |
| `dsv41-1214-loom-ab-looped` | 41/48 | 85.4% | 2.1% | 13.05 | 3384.2 | 3010.1 | 395.9 | 508.2 | 6 |

## Paired comparisons (positive delta = reference is slower/more joules; i.e. positive favors second-named arm)

| Comparison | Common | Δ Wall s (ref − arm) [95% CI] | Δ J (ref − arm) [95% CI] | McNemar b/c (p) |
|---|---:|---|---|---|
| dsv41-1214-loom-ab-efficient vs dsv41-1214-loom-ab | 48 | 0.219 (-0.2788, 0.8874) | 50.1 (-81.6531, 224.8935) | 0/0 (p=1.0) |
| dsv41-1214-loom-ab-wide-t1 vs dsv41-1214-loom-ab | 48 | 0.4 (-0.0762, 1.0601) | 100.6 (-23.5173, 272.9571) | 0/1 (p=1.0) |
| dsv41-1214-loom-ab-looped vs dsv41-1214-loom-ab | 48 | -8.307 (-18.5832, -1.2757) | -2162.5 (-4830.1944, -335.5442) | 4/0 (p=0.125) |
