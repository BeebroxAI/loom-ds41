#!/usr/bin/env python3
"""Draw 2x2 QW8 non-L1 loopback result chart from measured analysis.json."""
import json
from PIL import Image, ImageDraw, ImageFont

A = json.load(open('/tmp/qw8_final/analysis.json'))
OUT = '/home/cylon_halo1_ai/AI-Takeover_NC/strix1/DS41/figures-2026-12-23/fig_qw8_nonl1_results.png'

def F(sz, bold=False):
    p = '/usr/share/fonts/google-noto-sans-fonts/NotoSans-Bold.ttf' if bold else '/usr/share/fonts/google-noto-sans-fonts/NotoSans-Regular.ttf'
    try:
        return ImageFont.truetype(p, sz)
    except Exception:
        return ImageFont.load_default()


def B(sz):
    return F(sz, True)


INK = '#1b1f24'
MUTED = '#5b6470'
GRID = '#dfe4ea'
GREY = '#64748b'
BLUE = '#2563eb'
CYAN = '#06b6d4'
RED = '#dc2626'
GREEN = '#16a34a'

W, H = 1720, 1180
img = Image.new('RGB', (W, H), 'white')
d = ImageDraw.Draw(img)


def txt(x, y, s, font, col=INK):
    d.text((x, y), s, font=font, fill=col)


def ctr(cx, y, s, font, col=INK):
    bb = d.textbbox((0, 0), s, font=font)
    d.text((cx - (bb[2] - bb[0]) / 2, y), s, font=font, fill=col)


def panel_title(x, y, s):
    txt(x, y, s, B(22), INK)


def bars_group(ox, oy, w, h, vals, colors, labels, ymax, unit_fmt=lambda v: f'{v:.2f}', whiskers=None):
    for i in range(5):
        yy = oy + h - (i * h / 4)
        d.line([(ox, yy), (ox + w, yy)], fill=GRID, width=1)
        ctr(ox - 24, yy - 7, f'{ymax*i/4:.0f}', F(11), MUTED)
    n = len(vals)
    slot = w / max(n, 1)
    bw = min(92, int(slot * 0.55))
    base_y = oy + h
    d.line([(ox, base_y), (ox + w, base_y)], fill=INK, width=2)
    for i, v in enumerate(vals):
        cx = int(ox + slot * (i + 0.5))
        bh = max(2, int(v / ymax * h))
        ytop = base_y - bh
        d.rectangle([cx - bw // 2, ytop, cx + bw // 2, base_y], fill=colors[i])
        label = unit_fmt(v)
        if bh >= 34:
            ctr(cx, ytop + 7, label, B(14), '#ffffff')
        else:
            ctr(cx, ytop - 22, label, B(13), INK)
        if whiskers and whiskers[i] and bh < 28:
            ctr(cx, ytop - 42, whiskers[i], F(10), MUTED)
        lines = labels[i].split('\n')
        for j, ln in enumerate(lines):
            ctr(cx, base_y + 10 + j * 18, ln, F(12) if j == 0 else F(11), INK if j == 0 else MUTED)


txt(38, 24, 'Non-L1 QW8 (W8A16 folded W_eff via hipBLASLt) loopback A/B - measured verdict: NOT promoted', B(27), INK)
txt(38, 62, 'strix4+strix3 TP2 loopback, non-L1 model profiles (-efficient profile 1, -wide-t1 profile 2); profile 0 (L1) untouched. Production M2 restored and verified after.', F(16), MUTED)

arms = ['QW_OFF', 'QW_ON_ALL', 'QW_ON_CORE']
colors = [GREY, BLUE, CYAN]
names = ['QW_OFF\n(QW8 flag off)', 'QW_ON_ALL\n(all mm linears)', 'QW_ON_CORE\n(wq_a + wkv only)']

# Panel 1: Cold non-L1 64K TTFT medians
panel_title(50, 112, 'A. Non-L1 (-efficient) cold 64K median TTFT (s) - lower is better')
ttfts = [A['arms'][a]['cold_eff']['median_ttft_s'] for a in arms]
wsk = []
for a in arms:
    c = A['arms'][a]['cold_eff']
    wsk.append(f"{c['min_ttft_s']:.1f}-{c['max_ttft_s']:.1f}")
bars_group(90, 180, 680, 310, ttfts, colors, names, 60.0, lambda v: f'{v:.2f}s', whiskers=wsk)
for i, a in enumerate(arms):
    cx = int(90 + 680 * (i + 0.5) / 3)
    ctr(cx, 535, f"{A['arms'][a]['cold_eff']['median_tps']:.0f} t/s med (includes QLC)", F(12), MUTED)

# Panel 2: Rank-0 zip_clocks attn vs moe_prod (control phase)
panel_title(890, 112, 'B. Rank-0 GPU phase medians from zip_clocks (s, 8 timed runs) - attn slowed')
ox, oy, w, h = 940, 180, 690, 310
attn_vals = [A['arms'][a]['zc_eff_r0']['attn'] for a in arms]
moe_vals = [A['arms'][a]['zc_eff_r0']['moe_prod'] for a in arms]
for i in range(5):
    yy = oy + h - (i * h / 4)
    d.line([(ox, yy), (ox + w, yy)], fill=GRID, width=1)
    ctr(ox - 24, yy - 7, f'{18*i/4:.0f}', F(11), MUTED)
slot = w / 3
for i in range(3):
    cx = int(ox + slot * (i + 0.5))
    # group of 2 bars: attn (blue) and moe_prod (light gray control)
    bw = 62
    va, vm = attn_vals[i], moe_vals[i]
    ya, ym = oy + h - int(va / 18 * h), oy + h - int(vm / 18 * h)
    d.rectangle([cx - 70, ya, cx - 70 + bw, oy + h], fill=BLUE)
    d.rectangle([cx + 6, ym, cx + 6 + bw, oy + h], fill='#94a3b8')
    ctr(cx - 39, ya + 6, f'{va:.2f}', B(14), '#ffffff')
    ctr(cx + 37, ym + 6, f'{vm:.2f}', B(14), '#111827')
    for j, ln in enumerate(names[i].split('\n')):
        ctr(cx, oy + h + 10 + j * 18, ln, F(12) if j == 0 else F(11), INK if j == 0 else MUTED)
d.line([(ox, oy + h), (ox + w, oy + h)], fill=INK, width=2)
txt(ox + 20, oy + 6, 'blue = attn phase (QW8 active here)', F(13), BLUE)
txt(ox + 260, oy + 6, 'gray = moe_prod (control, unchanged)', F(13), '#475569')
ctr(ox + 100, oy + h + 52, 'attn: 11.16 -> 12.16 (+9.0%) / 11.76 (+5.5%); moe_prod flat (13.33 -> 13.38 / 13.57)', F(12), RED)

# Panel 3: Quality on non-L1 profiles
panel_title(50, 636, 'C. Non-L1 quality: needle retrieval and non-thinking solve rates')
ox2, oy2, w2, h2 = 90, 708, 680, 270
for i in range(5):
    yy = oy2 + h2 - (i * h2 / 4)
    d.line([(ox2, yy), (ox2 + w2, yy)], fill=GRID, width=1)
    ctr(ox2 - 24, yy - 7, f'{100*i/4:.0f}%', F(11), MUTED)
slot2 = w2 / 3
for i, a in enumerate(arms):
    cx = int(ox2 + slot2 * (i + 0.5))
    eff_rate = float(A['arms'][a]['econ_eff_md']['rate'].rstrip('%'))
    wide_rate = float(A['arms'][a]['econ_wide_md']['rate'].rstrip('%'))
    y1, y2 = oy2 + h2 - int(eff_rate / 100 * h2), oy2 + h2 - int(wide_rate / 100 * h2)
    bw = 56
    d.rectangle([cx - 66, y1, cx - 66 + bw, oy2 + h2], fill=BLUE)
    d.rectangle([cx + 8, y2, cx + 8 + bw, oy2 + h2], fill=GREEN)
    ctr(cx - 38, y1 + 4, A['arms'][a]['econ_eff_md']['solved'], B(13), '#ffffff')
    ctr(cx + 36, y2 + 4, A['arms'][a]['econ_wide_md']['solved'], B(13), '#ffffff')
    for j, ln in enumerate(names[i].split('\n')):
        ctr(cx, oy2 + h2 + 8 + j * 17, ln, F(11), INK if j == 0 else MUTED)
    ctr(cx, oy2 + h2 + 50, f"needle {A['arms'][a]['needle_eff']['needles_hit']}/6", B(12), GREEN)
d.line([(ox2, oy2 + h2), (ox2 + w2, oy2 + h2)], fill=INK, width=2)
txt(ox2 + 16, oy2 + 4, 'blue = -efficient solved/24, green = -wide-t1 solved/24; all 83.3% and 91.7%', F(12), MUTED)

# Panel 4: L1 parity and memory / verdict box
panel_title(890, 636, 'D. L1 parity and QW8 weight memory cost')
bx, by = 920, 708
rows = [
    ('L1 parity (33 greedy token hashes)', 'PASS 33/33 on all 3 arms', GREEN),
    ('L1 with QW8 flag ON (QW_ON_ALL/CORE)', '33/33 PASS (L1 never uses QW8)', GREEN),
    ('Needle single-hit answers on -efficient', '6/6 correct on all arms', GREEN),
    ('QW8 table memory per rank', '1,858.6 MiB packed INT8 + scales', RED),
    ('Fixed QW8 workspaces per rank', '+64 MiB (xh_bf + Lt workspace)', RED),
    ('End-to-end non-L1 prefill speed', 'Slower (attn +5.5% to +9.0%)', RED),
    ('Decision', 'Keep default OFF, do NOT promote', RED),
]
y = by
for k, v, col in rows:
    txt(bx, y, k, F(15), INK)
    txt(bx + 370, y, v, B(15), col)
    y += 40

d.line([(38, 1100), (W - 38, 1100)], fill=GRID, width=1)
txt(38, 1112, 'Why slower than microbench: isolated test pre-created Lt descriptors once and reused cache-warm constant weights; engine path creates/destroys 4 Lt descriptors per call,', F(13), MUTED)
txt(38, 1132, 'writes dequantized BF16 weights to ws.w then re-reads them from memory, and pays per-call host launch cost across thousands of small mm calls. Production stays stock M2.', F(13), MUTED)

img.save(OUT)
print('saved', OUT)
