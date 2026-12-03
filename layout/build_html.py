import re, html, shutil

d = open("x/word/document.xml", encoding="utf-8").read()
inner = d[d.find("<w:body>") + 8:d.rfind("</w:body>")]
blocks = re.findall(r'<w:p\b[^>]*>.*?</w:p>|<w:tbl>.*?</w:tbl>', inner, re.S)

ENT = {"&apos;": "'", "&#39;": "'", "&quot;": '"', "&lt;": "<", "&gt;": ">", "&amp;": "&"}


def clean(t):
    for _ in range(3):
        for k, v in ENT.items():
            t = t.replace(k, v)
    return t


def runtext(p):
    out = []
    for r in re.findall(r'<w:r\b.*?</w:r>', p, re.S):
        if "<w:drawing" in r:
            out.append("@@IMG@@")
            continue
        t = "".join(re.findall(r'<w:t[^>]*>(.*?)</w:t>', r, re.S))
        if not t:
            if "<w:br/>" in r:
                out.append("<br/>")
            continue
        txt = html.escape(clean(t))
        if re.search(r'<w:b/>|<w:b w:val="1"|<w:b w:val="true"', r):
            txt = f"<strong>{txt}</strong>"
        out.append(txt)
    return "".join(out).strip()


def celltext(tc):
    ps = re.findall(r'<w:p\b[^>]*>.*?</w:p>', tc, re.S)
    parts = [x for x in (runtext(p) for p in ps) if x]
    return "<br/>".join(parts)


out = []
for b in blocks:
    if b.startswith("<w:tbl>"):
        rows = re.findall(r'<w:tr\b.*?</w:tr>', b, re.S)
        grid = []
        for tr in rows:
            tcs = re.findall(r'<w:tc>.*?</w:tc>', tr, re.S)
            widths = [int(re.search(r'w:w="(\d+)"', tc).group(1)) for tc in tcs]
            grid.append((widths, [celltext(tc) for tc in tcs]))
        tot = sum(grid[0][0])
        out.append("<table>")
        for ri, (w, cells) in enumerate(grid):
            tag = "th" if ri == 0 else "td"
            tds = "".join(
                f'<{tag} style="width:{w[j] / tot * 100:.1f}%">{cells[j]}</{tag}>'
                for j in range(len(cells)))
            out.append(f"<tr>{tds}</tr>")
        out.append("</table>")
        continue
    st = re.search(r'<w:pStyle w:val="([^"]+)"', b)
    st = st.group(1) if st else ""
    txt = runtext(b)
    if "@@IMG@@" in txt:
        out.append('<figure><img src="fig1.png" alt="图 1"/></figure>')
        continue
    if not txt:
        continue
    plain = re.sub(r"<[^>]+>", "", txt).lstrip("\u3000 \t")
    if st == "Heading1":
        out.append(f'<h1 class="title">{txt}</h1>')
    elif st == "Heading2":
        out.append(f"<h2>{txt}</h2>")
    elif st == "Heading3":
        out.append(f"<h3>{txt}</h3>")
    elif re.match(r"^(表|图)\s*\d", plain):
        out.append(f'<p class="caption">{txt}</p>')
    elif plain.startswith("CM-2 论文"):
        out.append(f'<p class="byline">{txt}</p>')
    else:
        out.append(f"<p>{txt}</p>")

css = """
@page{size:A4;margin:20mm 22mm 18mm 22mm;}
html{-webkit-print-color-adjust:exact;}
body{font-family:"Noto Serif CJK SC",serif;font-size:10.3pt;line-height:1.72;color:#111;text-align:justify;margin:0;}
h1.title{font-family:"Noto Sans CJK SC",sans-serif;font-size:19pt;line-height:1.45;text-align:center;margin:6mm 0 3mm;font-weight:700;}
p.byline{text-align:center;font-size:9.6pt;color:#555;margin:0 0 9mm;border-bottom:0.6pt solid #bbb;padding-bottom:4mm;}
h2{font-family:"Noto Sans CJK SC",sans-serif;font-size:14pt;font-weight:700;margin:9mm 0 3.4mm;border-left:3pt solid #333;padding-left:3mm;}
h3{font-family:"Noto Sans CJK SC",sans-serif;font-size:11pt;font-weight:700;margin:6mm 0 2.4mm;break-after:avoid;}
p{margin:0 0 1.9mm;text-indent:2em;text-align:justify;word-wrap:break-word;}
p.caption{text-indent:0;text-align:center;font-size:9.2pt;color:#333;margin:4mm 0 2.2mm;line-height:1.5;break-after:avoid;}
figure{margin:5mm 0 1mm;text-align:center;break-inside:avoid;}
figure img{width:100%;}
table{width:100%;border-collapse:collapse;font-size:8.6pt;line-height:1.45;margin:1mm 0 5mm;break-inside:avoid;}
th,td{border:0.5pt solid #999;padding:1.6mm 1.6mm;text-align:left;vertical-align:top;word-wrap:break-word;}
th{background:#f2f2f2;font-family:"Noto Sans CJK SC",sans-serif;font-weight:700;}
strong{font-family:"Noto Sans CJK SC",sans-serif;font-weight:700;}
"""
h = ('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>长明</title><style>'
     + css + "</style></head><body>\n" + "\n".join(out) + "\n</body></html>")
open("paper.html", "w", encoding="utf-8").write(h)
print("html", len(h), "blocks", len(out))
