#!/usr/bin/env python3
"""Draw final prefill fix A/B chart from raw window JSON artifacts."""
import glob
import json
import os
import statistics as st
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "/home/cylon_halo1_ai/AI-Takeover_NC/strix1/DS41/figures-2026-12-23"
cands = glob.glob("/usr/share/fonts/**/NotoSans-Regular.ttf", recursive=True) + glob.glob("/usr/share/fonts/**/Cantarell-Regular.otf", recursive=True)
bcands = glob.glob("/usr/share/fonts/**/NotoSans-Bold.ttf", recursive=True) + glob.glob("/usr/share/fonts/**/Cantarell-Bold.otf", recursive=True)
F = lambda s: ImageFont.truetype(cands[0], s)
B = lambda s: ImageFont.truetype(bcands[0] if bcands else cands[0], s)
INK, MUTED, GRID = "#182230", "#5b6574", "#dfe5ec"


def dc(d, x, y, s, f, fill=INK):
    w = d.textbbox((0, 0), s, font=f)[2]
    d.text((x - w / 2, y), s, font=f, fill=fill)


def cold_vals(path):
    if path.endswith("_suite.json"):
        s = json.load(open(path))
        return [r["pre_tps_prefill_s"] for r in s["prefill"] if r["size"] == 65536]
    d = json.load(open(path))
    return [r["prompt_tokens"] / r["prefill_s"] for r in d["runs"] if r.get("prefill_s") and r.get("cached_tokens", 0) < 64]


bars = [
    ("M2 base\n(prof2 4r)", "/tmp/prof_results/win3/M2_base_suite.json", "#8c96a5", None),
    ("M2 base\n(pfix2 5r)", "/tmp/pfix_results/win2_real/M2_conc_base_cold.json", "#6f8299", "/tmp/pfix_results/win2_real/M2_conc_base_conc.json"),
    ("M2 base\n(pfc 4r)", "/tmp/pfix_results/win3_pfc/M2_base_c_cold.json", "#6f8299", "/tmp/pfix_results/win3_pfc/M2_base_c_conc.json"),
    ("O_DIRECT\nonly", "/tmp/pfix_results/win2/PFA_wdirect_prot_cold.json", "#d9534f", None),
    ("O_DIRECT +\nflag-wait", "/tmp/pfix_results/win2_real/PFB_wdirect_prot_cold.json", "#e37b74", None),
    ("Buffered +\nflag-wait", "/tmp/pfix_results/win2_real/PFB_buf_prot_cold.json", "#e6a23c", "/tmp/pfix_results/win2_real/PFB_buf_prot_conc.json"),
    ("MoE\njoint-all", "/tmp/pfix_results/win3_pfc/PFC_joint_all_cold.json", "#9467bd", "/tmp/pfix_results/win3_pfc/PFC_joint_all_conc.json"),
    ("R1 plain\nweight cache", "/tmp/pfix_results/win3_pfc/M2_r1plainwc_cold.json", "#57a773", "/tmp/pfix_results/win3_pfc/M2_r1plainwc_conc.json"),
]

img = Image.new("RGB", (1760, 960), "white")
d = ImageDraw.Draw(img)
d.text((40, 20), "Prefill Fix A/B — Cold 64K Throughput (cached=0) and Concurrency Trade-offs", font=B(26), fill=INK)
d.text((40, 58), "Bars: median tok/s over 4–6 timed runs; whiskers: min–max. Bottom panel: 2 decoding streams live during a cold 64K prefill.", font=F(15), fill=MUTED)

x0, yb, ph = 80, 500, 380
for tps in range(0, 2401, 400):
    y = yb - ph * tps / 2400.0
    d.line([(x0, y), (1710, y)], fill=GRID, width=1)
    d.text((20, y - 8), f"{tps}", font=F(12), fill=MUTED)
# target line at 2400
d.line([(x0, yb - ph), (1710, yb - ph)], fill="#c9302c", width=3)
d.text((x0 + 4, yb - ph - 26), "Target 2,400 tok/s", font=B(14), fill="#c9302c")

gw = 205
for i, (lbl, path, col, cp) in enumerate(bars):
    vals = cold_vals(path)
    med, lo, hi = st.median(vals), min(vals), max(vals)
    bx = x0 + i * gw + 40
    bw = 86
    ytop = yb - ph * med / 2400.0
    d.rectangle([bx, ytop, bx + bw, yb], fill=col)
    cx = bx + bw / 2
    ylo, yhi = yb - ph * lo / 2400.0, yb - ph * hi / 2400.0
    d.line([(cx, ylo), (cx, yhi)], fill="#222222", width=3)
    d.line([(cx - 7, ylo), (cx + 7, ylo)], fill="#222222", width=3)
    d.line([(cx - 7, yhi), (cx + 7, yhi)], fill="#222222", width=3)
    dc(d, cx, ytop + 8, f"{med:.0f}", B(15), "#ffffff")
    for j, ln in enumerate(lbl.split("\n")):
        dc(d, cx, yb + 10 + j * 19, ln, F(13), INK)
    dc(d, cx, yb + 52, f"{lo:.0f}–{hi:.0f}", F(11), MUTED)

# Bottom concurrency bars (prefill tok/s + decode ITL p95 annotation)
cyb, cph = 845, 130
d.text((40, 605), "Concurrency: 2 decoding streams live during one cold 64K prompt (bar height = prefill t/s, 0–1,600 scale; decode ITL p95 below).", font=B(15), fill=INK)
for tick in (0, 800, 1600):
    yy = cyb - cph * tick / 1600.0
    d.line([(x0, yy), (1710, yy)], fill=GRID if tick else "#666666", width=1)
    d.text((25, yy - 7), str(tick), font=F(11), fill=MUTED)
for i, (lbl, path, col, cp) in enumerate(bars):
    if not cp or not os.path.exists(cp):
        bx = x0 + i * gw + 40
        dc(d, bx + 43, cyb - 28, "not run on", F(10), MUTED)
        dc(d, bx + 43, cyb - 14, "this test", F(10), MUTED)
        continue
    s = json.load(open(cp)).get("summary", {})
    if not s.get("conc_prefill_tps"):
        continue
    tps = s["conc_prefill_tps"]
    stms = s.get("decode_streams") or []
    p95 = round(st.median(x["itl_during"]["p95"] for x in stms if x.get("itl_during")))
    bx = x0 + i * gw + 40
    bw = 86
    # scale concurrency 0..1600 t/s into cph
    h = cph * tps / 1600.0
    d.rectangle([bx, cyb - h, bx + bw, cyb], fill=col)
    dc(d, bx + bw / 2, cyb - h - 22, f"{tps:.0f} t/s", B(12), INK)
    dc(d, bx + bw / 2, cyb + 6, f"ITL p95 {p95}ms", F(11), MUTED)

out = os.path.join(OUT_DIR, "fig_pf_fix_ab_results.png")
img.save(out)
print("saved", out)
