#!/usr/bin/env python3
"""Render DS41 prefill Markdown report to a standalone HTML with embedded base64 figures."""
import base64
import html
import os
import re
import sys

src_md, out_html, fig_dir = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(src_md).read()


def inline(s):
    s = html.escape(s)
    s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
    s = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', s)
    s = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', s)
    return s


lines = text.splitlines()
out = []
i = 0
in_code = False
code_buf = []
code_lang = ''

while i < len(lines):
    line = lines[i]
    if line.startswith('```'):
        if not in_code:
            in_code = True
            code_lang = line[3:].strip()
            code_buf = []
        else:
            cls = 'mermaid' if code_lang == 'mermaid' else ''
            body = html.escape('\n'.join(code_buf))
            if code_lang == 'mermaid':
                out.append(f'<pre class="{cls}">{body}</pre>')
            else:
                out.append(f'<pre><code>{body}</code></pre>')
            in_code = False
        i += 1
        continue
    if in_code:
        code_buf.append(line)
        i += 1
        continue

    m_img = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', line.strip())
    if m_img:
        alt, rel = m_img.group(1), m_img.group(2)
        p = os.path.join(fig_dir, os.path.basename(rel)) if fig_dir else rel
        if os.path.exists(p):
            b64 = base64.b64encode(open(p, 'rb').read()).decode()
            out.append(f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>')
        else:
            out.append(f'<p><em>[missing image {html.escape(rel)}]</em></p>')
        i += 1
        continue

    if line.startswith('#'):
        n = len(line) - len(line.lstrip('#'))
        out.append(f'<h{n}>{inline(line[n:].strip())}</h{n}>')
        i += 1
        continue
    if line.strip() == '---':
        out.append('<hr>')
        i += 1
        continue

    # Markdown table
    if line.startswith('|') and i + 1 < len(lines) and re.match(r'^\|[\s:|-]+\|$', lines[i + 1].strip()):
        hdr = [c.strip() for c in line.strip().strip('|').split('|')]
        i += 2
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')])
            i += 1
        t = ['<div class="twrap"><table><thead><tr>']
        for h in hdr:
            t.append(f'<th>{inline(h)}</th>')
        t.append('</tr></thead><tbody>')
        for r in rows:
            t.append('<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in r) + '</tr>')
        t.append('</tbody></table></div>')
        out.append(''.join(t))
        continue

    if re.match(r'^\s*[-*] ', line):
        out.append('<ul>')
        while i < len(lines) and re.match(r'^\s*[-*] ', lines[i]):
            item = re.sub(r'^\s*[-*] ', '', lines[i])
            out.append(f'<li>{inline(item)}</li>')
            i += 1
        out.append('</ul>')
        continue

    if line.strip():
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(('#', '|', '```', '- ', '* ', '![')) and lines[i].strip() != '---':
            para.append(lines[i])
            i += 1
        out.append(f'<p>{inline(" ".join(x.strip() for x in para))}</p>')
        continue
    i += 1

css = """
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 1180px; margin: 28px auto; padding: 0 24px; color: #1b2430; line-height: 1.52; }
h1 { border-bottom: 3px solid #2b5d99; padding-bottom: 10px; }
h2 { border-bottom: 1px solid #d8e0ea; padding-bottom: 6px; margin-top: 34px; color: #173a63; }
h3 { margin-top: 24px; color: #24486e; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; margin: 12px 0; }
.twrap { overflow-x: auto; }
th, td { border: 1px solid #d8e0ea; padding: 6px 8px; text-align: left; vertical-align: top; }
th { background: #eef3f9; font-weight: 600; }
tbody tr:nth-child(even) { background: #fafbfd; }
code { background: #f1f4f8; padding: 1px 4px; border-radius: 3px; font-size: 12.5px; font-family: ui-monospace, 'SF Mono', Consolas, monospace; }
pre { background: #f5f7fa; border: 1px solid #dce3ec; padding: 12px; overflow-x: auto; border-radius: 5px; font-size: 12px; }
pre code { background: none; padding: 0; }
figure { margin: 18px 0; border: 1px solid #e2e8f0; border-radius: 6px; padding: 10px; background: #fff; }
figure img { width: 100%; height: auto; display: block; }
figcaption { font-size: 12px; color: #5b6574; margin-top: 6px; text-align: center; }
hr { border: 0; border-top: 1px solid #d8e0ea; margin: 28px 0; }
.mermaid { font-family: ui-monospace, monospace; }
"""

doc = f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>DS41 64K Prefill Profile and Optimisation Report</title><style>{css}</style></head><body>\n" + '\n'.join(out) + '\n</body></html>'
open(out_html, 'w').write(doc)
print("wrote", out_html, len(doc))
