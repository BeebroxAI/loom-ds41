#!/usr/bin/env python3
"""Chart for P6 (chunk_rows=4096 nm=64) and P5 (LDS-union sparse_attn) loopback A/B window."""
import json
import statistics as st
from PIL import Image, ImageDraw, ImageFont

RES = "/tmp/p65_results"
OUT = "/home/cylon_halo1_ai/AI-Takeover_NC/strix1/DS41/figures-2026-12-23/fig_pf_p5_p6_results.png"

import glob
cands = glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True) + glob.glob("/usr/share/fonts/**/LiberationSans-Regular*", recursive=True)
bcands = glob.glob("/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True) + glob.glob("/usr/share/fonts/**/LiberationSans-Bold*", recursive=True)
font_p = cands[0]
bold_p = bcands[0] if bcands else cands[0]
F = lambda s: ImageFont.truetype(font_p, s)
B = lambda s: ImageFont.truetype(bold_p, s)

INK = "#1d2433"
MUTED = "#5b6574"
GRID = "#e6eaf0"

names = ["M2_base_a", "P6_only", "P5_only", "P6_P5", "M2_base_b"]
labels = ["M2 base A\n(M2 prod)", "P6 only\n4K chunk nm64", "P5 only\nLDS sparse_attn", "P6 + P5\ncombined", "M2 base B\n(M2 prod)"]
colors = ["#6f8299", "#d9534f", "#4c78a8", "#b04a46", "#6f8299"]

pre_s, med_tps, clean_med_tps, mins, maxs, conc_tps, itl95 = [], [], [], [], [], [], []
for n in names:
    d = json.load(open(f"{RES}/{n}_cold.json"))
    c = json.load(open(f"{RES}/{n}_conc.json"))["summary"]
    ps = [r["prefill_s"] for r in d["runs"]]
    tps = [r["prefill_tps"] for r in d["runs"]]
    clean = [t for x, t in zip(ps, tps) if x < 40.0]
    pre_s.append(ps)
    med_tps.append(st.median(tps))
    clean_med_tps.append(st.median(clean) if clean else None)
    mins.append(min(tps)); maxs.append(max(tps))
    conc_tps.append(c["conc_prefill_tps"])
    p95s = [ds["itl_during"]["p95"] for ds in c["decode_streams"] if ds.get("itl_during")]
    itl95.append(round(st.median(p95s)))

r0 = json.load(open(f"{RES}/r0_phases.json"))
def mean_phases(idx_list):
    runs = [r0[k]["phase_s_runs"][i] for k, i in idx_list]
    keys = runs[0].keys()
    return {k: st.mean(r[k] for r in runs) for k in keys}

# clean-run phase means per arm (index of clean runs in r0 order)
ph_clean = {
    "M2 clean": mean_phases([("M2_base_a", 0), ("M2_base_a", 1), ("M2_base_a", 3)]),
    "P5 clean": mean_phases([("P5_only", 2), ("P5_only", 3), ("P5_only", 4), ("P5_only", 5)]),
    "P6 clean (n=1)": mean_phases([("P6_only", 0)]),
}

W, H = 1800, 1160
img = Image.new("RGB", (W, H), "#ffffff")
d = ImageDraw.Draw(img)

def text_c(x, y, s, fnt, fill=INK):
    bb = d.textbbox((0, 0), s, font=fnt)
    d.text((x - (bb[2] - bb[0]) / 2, y), s, font=fnt, fill=fill)

def text_r(x, y, s, fnt, fill=INK):
    bb = d.textbbox((0, 0), s, font=fnt)
    d.text((x - (bb[2] - bb[0]), y), s, font=fnt, fill=fill)

d.text((45, 18), "DS41 Loom TP2 — P6 (4K chunk, nm=64 native place) & P5 (LDS-union sparse_attn) loopback A/B", font=B(26), fill=INK)
d.text((45, 55), "Window p65win-20261223T085717Z · 65,536-token prompts, cached_tokens=0 on all runs · L1 33/33 and draft parity 2/2 PASS on every arm · production M2 restored", font=F(16), fill=MUTED)

# Panel 1
d.text((45, 92), "1. Solo cold 64K prefill (bars = all-6-run median, whiskers = min–max, inner line = clean-run median <40 s)", font=B(18), fill=INK)
px0, py0, pw, ph = 85, 140, 1660, 330
ymax = 2600
for gv in range(0, 2601, 400):
    yy = py0 + ph - (gv / ymax) * ph
    d.line([(px0, yy), (px0 + pw, yy)], fill="#d9534f" if gv == 2400 else GRID, width=2 if gv == 2400 else 1)
    text_r(px0 - 10, yy - 9, str(gv), F(14), MUTED)
d.text((px0 + pw - 120, py0 + ph - (2400 / ymax) * ph - 22), "2,400 target", font=B(14), fill="#d9534f")

slot_w = pw / len(names)
for i in range(len(names)):
    cx = px0 + slot_w * (i + 0.5)
    bw = 120
    ytop = py0 + ph - (med_tps[i] / ymax) * ph
    ybot = py0 + ph
    d.rectangle([cx - bw / 2, ytop, cx + bw / 2, ybot], fill=colors[i])
    # min-max whisker
    ymn = py0 + ph - (mins[i] / ymax) * ph
    ymx = py0 + ph - (maxs[i] / ymax) * ph
    d.line([(cx, ymn), (cx, ymx)], fill=INK, width=3)
    d.line([(cx - 18, ymn), (cx + 18, ymn)], fill=INK, width=3)
    d.line([(cx - 18, ymx), (cx + 18, ymx)], fill=INK, width=3)
    text_c(cx, ytop + 10, f"{med_tps[i]:.0f}", B(21), "#ffffff")
    if clean_med_tps[i]:
        d.rectangle([cx - bw/2 + 5, ytop + 38, cx + bw/2 - 5, ytop + 60], fill=colors[i])
        text_c(cx, ytop + 40, f"clean {clean_med_tps[i]:.0f}", F(13), "#e8f0ff")
    for j, s in enumerate(labels[i].split("\n")):
        text_c(cx, ybot + 12 + j * 21, s, B(15) if j == 0 else F(14), INK if j == 0 else MUTED)
d.rectangle([px0 + 10, py0 + 44, px0 + 1100, py0 + 72], fill="#ffffff")
d.text((px0 + 16, py0 + 47), "Bars show all-6-run median (big white number); 'clean' line inside bar = median of runs with prefill < 40 s (no QLC Engram stall; P6 clean n=1).", font=F(15), fill=MUTED)

# Panel 2: clean-run phase composition (horizontal stacked bars)
d.text((45, 535), "2. Rank-0 GPU phase sums on clean (<40 s) runs — P6's MoE gain is eaten by collectives & larger chunk stalls", font=B(18), fill=INK)
cats = [
    ("attn (GEMM + sparse_attn)", "attn", "#4c78a8"),
    ("moe_prod (routed experts)", "moe_prod", "#59a14f"),
    ("moe_whole + moe_down", "moe_whole_dn", "#8fcea8"),
    ("route", "route", "#b279a2"),
    ("eg_rows + x_engram", "eg", "#f28e2b"),
    ("x_attn + x_moe (TP gathers)", "x", "#e15759"),
]
def vals(pm):
    return {
        "attn": pm["attn"], "moe_prod": pm["moe_prod"],
        "moe_whole_dn": pm["moe_whole"] + pm["moe_down"], "route": pm["route"],
        "eg": pm["eg_rows"] + pm["x_engram"], "x": pm["x_attn"] + pm["x_moe"],
    }
bar_x0, bar_w, row_h = 215, 770, 46
by0 = 605
xscale = bar_w / 40.0
for gv in range(0, 45, 10):
    xx = bar_x0 + gv * xscale
    d.line([(xx, by0 - 8), (xx, by0 + 3 * 76)], fill=GRID, width=1)
    text_c(xx, by0 + 3 * 76 + 4, f"{gv}s", F(13), MUTED)
for i, (lab, pm) in enumerate(ph_clean.items()):
    yy = by0 + i * 76
    d.text((48, yy + 12), lab, font=B(14), fill=INK)
    cur = bar_x0
    vv = vals(pm)
    tot = 0.0
    for _, k, col in cats:
        w = vv[k] * xscale
        d.rectangle([cur, yy, cur + w, yy + row_h], fill=col)
        if w > 42:
            text_c(cur + w / 2, yy + 13, f"{vv[k]:.1f}", B(13), "#ffffff")
        cur += w
        tot += vv[k]
    d.text((cur + 10, yy + 12), f"Σ {tot:.1f}s", font=B(15), fill=INK)
ly = 868
for k, (lab, _, col) in enumerate(cats):
    col_i = k % 2
    row_i = k // 2
    lx = 60 + col_i * 430
    yy = ly + row_i * 28
    d.rectangle([lx, yy + 3, lx + 18, yy + 17], fill=col)
    d.text((lx + 24, yy), lab, font=F(14), fill=INK)

d.text((55, 965), "P6 (`chunk_rows=4096`) saves ~1.4 s on moe_prod and ~0.5 s on moe_whole, but costs ~+1.9 s in TP", font=B(14), fill=INK)
d.text((55, 987), "gathers (x_attn +1.1 s, x_moe +1.4 s) and its median runs stall 10–31 s in cross-rank x_engram waits.", font=F(14), fill=INK)
d.text((55, 1015), "Even P6's single clean run (37.92 s = 1,728 t/s) loses to M2 clean runs (35.4–36.8 s).", font=F(14), fill=MUTED)

# Panel 3: concurrency prefill tps + decode ITL p95
d.text((1055, 535), "3. Concurrency cold 64K (2 live decode streams)", font=B(18), fill=INK)
bx0, by_bot, bw_max = 1080, 920, 640
cmax = 1500.0
short_labs = ["M2 base A", "P6 only", "P5 only", "P6+P5", "M2 base B"]
for i in range(len(names)):
    yy = 595 + i * 70
    w = (conc_tps[i] / cmax) * 520
    d.text((1058, yy + 10), short_labs[i], font=B(14), fill=INK)
    d.rectangle([1160, yy, 1160 + w, yy + 34], fill=colors[i])
    d.text((1160 + w + 8, yy + 7), f"{conc_tps[i]:.0f}", font=B(14), fill=INK)
    d.text((1160, yy + 37), f"decode ITL p95 {itl95[i]:,.0f} ms", font=F(12), fill="#d9534f" if itl95[i] > 3000 else MUTED)
d.text((1058, 975), "P6 concurrency wrecks decode tail latency:", font=B(14), fill=INK)
d.text((1058, 997), "ITL p95 8,663 ms (vs ~1,205 ms on M2_base_a).", font=F(14), fill="#d9534f")
d.text((1058, 1028), "Verdict: neither P6 nor P5 promoted. Production stays on M2.", font=B(14), fill=INK)

img.save(OUT)
print("saved", OUT)
