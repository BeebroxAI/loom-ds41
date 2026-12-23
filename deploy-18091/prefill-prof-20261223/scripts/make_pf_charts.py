#!/usr/bin/env python3
"""Draw publication charts for the DS41 prefill profiling report using Pillow (no matplotlib needed)."""
import json
import os
import statistics as st
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "/home/cylon_halo1_ai/AI-Takeover_NC/strix1/DS41/figures-2026-12-23"
os.makedirs(OUT_DIR, exist_ok=True)

import glob
cands = glob.glob("/usr/share/fonts/**/NotoSans-Regular.ttf", recursive=True) + glob.glob("/usr/share/fonts/**/*LiberationSans-Regular*", recursive=True) + glob.glob("/usr/share/fonts/**/Cantarell-Regular.otf", recursive=True) + glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True)
bcands = glob.glob("/usr/share/fonts/**/NotoSans-Bold.ttf", recursive=True) + glob.glob("/usr/share/fonts/**/*LiberationSans-Bold*", recursive=True) + glob.glob("/usr/share/fonts/**/Cantarell-Bold.otf", recursive=True) + glob.glob("/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True)
fp = cands[0]
bp = bcands[0] if bcands else fp
F = lambda s: ImageFont.truetype(fp, s)
B = lambda s: ImageFont.truetype(bp, s)

BG = "#ffffff"
INK = "#182230"
MUTED = "#5b6574"
GRID = "#dfe5ec"


def draw_text_c(d, x, y, text, font, fill=INK):
    w = d.textbbox((0, 0), text, font=font)[2]
    d.text((x - w / 2, y), text, font=font, fill=fill)


# ---------- FIGURE 1 ----------
phases_data = json.load(open("/tmp/m2_64k_zip_phases.json"))
# runs 0..3 = solo 64K; run 4 = concurrency 64K (gap ~20.65s)
def buckets(ms):
    moe = sum(ms.get(k, 0) for k in ("moe_prod", "moe_whole", "route", "moe_down", "moe_gate", "mix_ffn")) / 1000
    attn = sum(ms.get(k, 0) for k in ("attn", "mix_attn", "x_attn")) / 1000
    eg = sum(ms.get(k, 0) for k in ("eg_rows", "eg_sum", "eg_gate", "x_engram")) / 1000
    other = sum(ms.get(k, 0) for k in ("x_moe", "cut", "embed", "head", "gap")) / 1000
    gap = ms.get("gap", 0) / 1000
    return moe, attn, eg, other, gap

img = Image.new("RGB", (1700, 880), BG)
d = ImageDraw.Draw(img)
d.text((40, 22), "DS41 TP2 Cold Prefill Profile — Where the 64K Time Goes (M2 production binaries)", font=B(26), fill=INK)
d.text((40, 60), "Left: GPU-stream event phases summed for 65,536-token cold prompts (cached_tokens=0). Right: cold prefill ladder vs 2,400 tok/s target.", font=F(16), fill=MUTED)

# Panel A (left) — use average of rank 0 and rank 1 per run (they differ <0.01s on total)
labels = [
    "Solo #1 (36.98 s)",
    "Solo #2 (42.63 s)",
    "Solo #3 (43.76 s)",
    "Solo #4 (36.70 s)",
    "2 decode + 64K prefill (57.80 s)",
]
idxs = [0, 1, 2, 3, 4]
seg_names = ["MoE total", "Attention + mixes", "Engram total", "Other colls / gap"]
seg_cols = ["#3b6fb6", "#57a773", "#d9534f", "#8c96a5"]

d.text((40, 100), "A. 64K prefill time budget by phase (rank 0 GPU-event clock)", font=B(19), fill=INK)
x0, xw = 345, 540  # plot span for 0..62 s
xmax = 62.0
for t in range(0, 63, 10):
    xx = x0 + xw * t / xmax
    d.line([(xx, 135), (xx, 545)], fill=GRID, width=1)
    draw_text_c(d, xx, 550, f"{t}s", F(13), MUTED)

for row, (lbl, i) in enumerate(zip(labels, idxs)):
    ms = phases_data[i]["r0"]
    moe, attn, eg, oth, gap = buckets(ms)
    tot = moe + attn + eg + oth
    y = 150 + row * 82
    d.text((40, y + 8), lbl, font=B(15) if row in (0, 4) else F(15), fill=INK)
    vals = [moe, attn, eg, oth]
    xx = x0
    for v, col in zip(vals, seg_cols):
        ww = xw * v / xmax
        d.rectangle([xx, y, xx + ww, y + 40], fill=col)
        if ww > 52:
            draw_text_c(d, xx + ww / 2, y + 10, f"{v:.1f}", F(14), "#ffffff")
        xx += ww
    # highlight concurrency gap inside "other"
    if gap > 1:
        d.rectangle([x0, y - 2, xx, y + 42], outline="#c9302c", width=2)
        d.text((x0 + 4, y + 45), f"includes {gap:.1f}s slice-pause 'gap'", font=F(12), fill="#c9302c")
    d.text((xx + 10, y + 9), f"{tot:.2f} s ({65536/tot:.0f} t/s)", font=B(14), fill=INK)

# Legend
lx = 40
for name, col in zip(seg_names, seg_cols):
    d.rectangle([lx, 605, lx + 20, 625], fill=col)
    d.text((lx + 24, 607), name, font=F(13), fill=INK)
    lx += 24 + d.textbbox((0, 0), name, font=F(13))[2] + 16

d.text((40, 648), "Key: non-Engram GPU work is ~34.5 s in every solo run; Engram time swings 1.7 s -> 9.2 s (and Engram I/O raises x_engram on peer).", font=B(14), fill=INK)
d.text((40, 675), "The 57.80 s concurrency bar includes 20.65 s of 'gap' (prefill paused between slices to run decoding streams, TF_FILL_SHARE=25).", font=F(14), fill=MUTED)

# Panel B (right): prefill ladder for M2_base, M2_qd64, M2_base_reads, M1
def load_ladder(path):
    s = json.load(open(path))
    out = {}
    for r in s["prefill"]:
        out.setdefault(r["size"], []).append(r["pre_tps_prefill_s"])
    return {k: (st.median(v), min(v), max(v)) for k, v in out.items()}

lad_m2 = load_ladder("/tmp/prof_results/win3/M2_base_suite.json")
lad_qd = load_ladder("/tmp/prof_results/win3/M2_qd64_suite.json")
lad_bl = load_ladder("/tmp/prof_results/win3/M2_base_reads_suite.json")
lad_m1 = load_ladder("/tmp/prof_results/win2/A_m1_suite.json")

px0, pw = 1010, 640
py0, ph = 140, 400
pmax = 2600.0
for t in range(0, 2601, 400):
    yy = py0 + ph - ph * t / pmax
    d.line([(px0, yy), (px0 + pw, yy)], fill=GRID, width=1)
    d.text((px0 - 50, yy - 8), f"{t}", font=F(12), fill=MUTED)
# target line
yt = py0 + ph - ph * 2400 / pmax
d.line([(px0, yt), (px0 + pw, yt)], fill="#c9302c", width=3)
d.text((px0 + 6, yt - 26), "Target: 2,400 tok/s at 64K (27.3 s)", font=B(14), fill="#c9302c")

sizes = [2048, 8192, 32768, 65536]
series = [("M1 (A_m1)", lad_m1, "#8c96a5"), ("M2 protected", lad_m2, "#3b6fb6"), ("M2 QD=64", lad_qd, "#e6a23c"), ("M2 baseline", lad_bl, "#57a773")]
bw = 26
group_w = pw / len(sizes)
for gi, sz in enumerate(sizes):
    gx = px0 + group_w * gi + 14
    for si, (name, data, col) in enumerate(series):
        med, lo, hi = data[sz]
        bx = gx + si * (bw + 4)
        bh = ph * med / pmax
        ytop = py0 + ph - bh
        d.rectangle([bx, ytop, bx + bw, py0 + ph], fill=col)
        # error whisker
        ylo = py0 + ph - ph * lo / pmax
        yhi = py0 + ph - ph * hi / pmax
        cx = bx + bw / 2
        d.line([(cx, ylo), (cx, yhi)], fill="#222222", width=2)
        d.line([(cx - 5, ylo), (cx + 5, ylo)], fill="#222222", width=2)
        d.line([(cx - 5, yhi), (cx + 5, yhi)], fill="#222222", width=2)
    draw_text_c(d, gx + 2 * (bw + 4) - 2, py0 + ph + 10, f"{sz//1024}K" if sz != 2048 else "2K", B(15), INK)

d.text((px0, 105), "B. Cold prefill tok/s (median, bars; min-max whiskers)", font=B(19), fill=INK)
lx = px0
for name, _, col in series:
    d.rectangle([lx, 565, lx + 18, 583], fill=col)
    d.text((lx + 21, 565), name, font=F(12), fill=INK)
    lx += 21 + d.textbbox((0, 0), name, font=F(12))[2] + 11

# Bottom summary box right
d.rectangle([990, 605, 1680, 760], outline=GRID, width=2, fill="#f8fafc")
d.text((1005, 616), "Reader-mode failures measured in loopback:", font=B(15), fill=INK)
d.text((1005, 644), "• engram_aio=1 (kernel AIO ring): 64K median 882 tok/s", font=F(14), fill="#a93226")
d.text((1005, 670), "• TF_DS_PROMPT_READS=baseline + QD=64: 2K/8K ~405 tok/s", font=F(14), fill="#a93226")
d.text((1005, 700), "• M2 WMMA dense_f16_mm barely moves prefill: main", font=F(14), fill=MUTED)
d.text((1005, 722), "  GEMMs are EXL3 k2=10 (attn) and pf MoE, not f16_mm.", font=F(14), fill=MUTED)

p1 = os.path.join(OUT_DIR, "fig_pf_64k_breakdown_and_ladder.png")
img.save(p1)

# ---------- FIGURE 2 ----------
img2 = Image.new("RGB", (1700, 860), BG)
d2 = ImageDraw.Draw(img2)
d2.text((40, 22), "DS41 Prefill Micro-Saturation — MoE Kernel Split and NVMe I/O Headroom", font=B(26), fill=INK)

# Panel A: MoE per 2048-token layer-chunk breakdown (measured on strix1 gfx1151 GPU)
d2.text((40, 95), "A. MoE prefill per 2048-token layer-chunk (strix1 gfx1151 microbench, exact kit + embedded kernels)", font=B(19), fill=INK)
mx0, mw = 330, 680
mmax = 32.0
for t in range(0, 33, 4):
    xx = mx0 + mw * t / mmax
    d2.line([(xx, 135), (xx, 430)], fill=GRID, width=1)
    draw_text_c(d2, xx, 435, f"{t} ms", F(12), MUTED)

moe_rows = [
    ("r=1024, nm=64 (current per-half)", [0.035, 0.90, 9.48, 5.23, 0.74]),
    ("r=2048, nm=64 (joint prod floor)", [0.05, 2.04, 12.26, 6.80, 1.47]),
    ("r=2048, nm=128 (kit gu/dn k6)", [0.11, 2.04, 16.42, 8.01, 1.47]),
    ("r=4096, nm=64 / 2 (per 2048 rows)", [0.04, 2.23, 10.49, 6.06, 1.48]),
]
m_labels = ["count+place", "rot", "gu (gate+up)", "down", "combine"]
m_cols = ["#8c96a5", "#c9a227", "#3b6fb6", "#57a773", "#9467bd"]
for row, (lbl, vals) in enumerate(moe_rows):
    y = 155 + row * 66
    d2.text((40, y + 10), lbl, font=F(14), fill=INK)
    xx = mx0
    for v, col in zip(vals, m_cols):
        ww = mw * v / mmax
        d2.rectangle([xx, y, xx + ww, y + 36], fill=col)
        if ww > 36:
            draw_text_c(d2, xx + ww / 2, y + 8, f"{v:.1f}", F(13), "#ffffff")
        xx += ww
    d2.text((xx + 10, y + 8), f"{sum(vals):.2f} ms", font=B(14), fill=INK)

lx = 40
for name, col in zip(m_labels, m_cols):
    d2.rectangle([lx, 485, lx + 18, 503], fill=col)
    d2.text((lx + 23, 484), name, font=F(14), fill=INK)
    lx += 23 + d2.textbbox((0, 0), name, font=F(14))[2] + 22

d2.text((40, 525), "Notes:", font=B(15), fill=INK)
notes = [
    "• gu (12.26 ms) + down (6.80 ms) = 84% of MoE product time. Trellis WMMA kernels run ~28–33 TF/s.",
    "• rot rotates x per assignment (7x redundancy by design of sorted layout); vectorized rewrite stayed 2.06 ms (bandwidth bound).",
    "• combine reads p=14,336 fp32 partial rows (~293 MB) in 1.47 ms -> ~228 GB/s: already at LPDDR5X bandwidth roof.",
    "• Attention EXL3 GEMM per 1024-row half: wq_a 0.41 + wkv 0.26 + wq_b 1.37 + 4x wo_a 1.33 + wo_b 1.19 = 4.56 ms (~9.1 ms / 2K chunk).",
    "• aux.sparse_attn (1024 rows, 512 picks) = 1.83 ms; occupancy 1 block/WGP (42.75 KB LDS, 215 regs).",
]
for i, t in enumerate(notes):
    d2.text((40, 552 + i * 26), t, font=F(13), fill=INK if i != 2 else "#1d6b3f")

# Panel B (right): NVMe random 4K IOPS
d2.text((1050, 95), "B. NVMe 4K random read IOPS", font=B(19), fill=INK)
nx0, ny = 1065, 150
bars = [
    ("S4", "live", 23000, "#d9534f"),
    ("S3", "live", 26000, "#e67700"),
    ("S4", "dio32", 128226, "#3b6fb6"),
    ("S4", "dio64", 159399, "#2b5d99"),
    ("S4", "buf32", 84333, "#8c96a5"),
    ("S3", "dio32", 65382, "#57a773"),
    ("S3", "dio64", 82733, "#3f8558"),
    ("S3", "buf32", 88436, "#8c96a5"),
]
bmax = 180000
bw2 = 44
for i, (l1, l2, val, col) in enumerate(bars):
    bx = 1065 + i * 70
    bh = 300 * val / bmax
    ytop = 150 + 300 - bh
    d2.rectangle([bx, ytop, bx + bw2, 450], fill=col)
    draw_text_c(d2, bx + bw2 / 2, ytop - 24, f"{val/1000:.0f}K", B(13), INK)
    draw_text_c(d2, bx + bw2 / 2, 456, l1, B(12), INK)
    draw_text_c(d2, bx + bw2 / 2, 474, l2, F(12), MUTED)

d2.text((1050, 505), "S4=strix4, S3=strix3; dio=O_DIRECT, buf=buffered. QLC NVMe on LUKS.", font=B(12), fill=INK)
bnotes = [
    "Live prefill achieves only 17K–32K physical IOPS",
    "(~120–187 MB/s, 100% util, 1.3–1.6 ms latency;",
    "slow runs 4–6 ms latency on strix4).",
    "Standalone O_DIRECT with 64 threads reaches",
    "159K IOPS on strix4 and 83K IOPS on strix3 —",
    "3–6x above what prefill currently extracts.",
]
for i, t in enumerate(bnotes):
    d2.text((1050, 535 + i * 26), t, font=F(13), fill=MUTED)

p2 = os.path.join(OUT_DIR, "fig_pf_kernel_and_nvme_saturation.png")
img2.save(p2)
print("saved", p1, p2)
