# Render structured research pages as offline HTML and Markdown with vector diagrams.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Temperature | Score-only selection | Open selection
# AISHELL2 | 0.49997 | 0.48265 | 0.48739
# Ali | 0.64909 | 0.61186 | 0.58721
# ASRU | 0.67372 | 0.67372 | 0.66969
# TALCS | 0.71834 | 0.71763 | 0.69092
# AISHELL | 0.07006 | 0.06846 | 0.06626
import html
import re
from pathlib import Path
import numpy as np

COL = ["#096b68", "#a64925", "#355891", "#85518a", "#655839"]
PAPER = Path("docs/nemo-course")
BASE = "https://github.com/NytePlus/READ/blob/experiment/reflect-mi/"
CSS = """
*{box-sizing:border-box}html{background:#e6ecef;color:#192f41;font:15px/1.62 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans CJK SC","Microsoft Yahei",Arial,sans-serif;-webkit-print-color-adjust:exact; print-color-adjust:exact}
body{margin:0}section{width:794px; height:1122px; margin:22px auto;background:#fff;position:relative;padding:38px 54px 46px;box-shadow:0 3px 18px #23344018}
main{display:flow-root}header,footer{display:flex;justify-content:space-between;align-items:center;font-size:11.5px;font-weight:600;letter-spacing:.7px;color:#526979}
header{border-bottom:1px solid #becbd0;padding-bottom:12px;margin-bottom:24px}header i{width:11px;height:11px;background:#087470;margin-right:8px;display:inline-block}
footer{position:absolute;bottom:27px;left:54px;right:54px;border-top:1px solid #becbd0;padding-top:10px}
h1,h2,h3{color:#122f48;letter-spacing:.15px}h1{font-size:36px;line-height:1.34;margin:8px 0 14px}h2{font-size:27px;line-height:1.36;margin:6px 0 16px}
h3{font-size:17px;line-height:1.45;margin:18px 0 5px}
.kicker{font-size:12px;color:#076b69;letter-spacing:1.2px;font-weight:650}
p{margin:6px 0 10px}strong,b{font-weight:650;color:#0b6664}p.lead{font-size:16.4px;line-height:1.65;color:#335269;margin:5px 0 14px}
aside{padding:12px 16px;border-left:3px solid #12847c;background:#eff7f6;margin:14px 0;line-height:1.55;font-size:14px}
aside.warn{border-color:#b55730;background:#fcf4ed;color:#693c20}aside.formula{border:0;background:#f1f4f8;text-align:center;color:#1b3852;font:17.6px/1.65 Georgia,"Times New Roman","PingFang SC",serif;padding:10px 8px}
small{display:block;font-size:12px;color:#526676;line-height:1.57;margin:6px 0}
table{width:100%;margin:11px 0 7px;border-collapse:collapse;line-height:1.4;font-size:13.5px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:6px 7px;vertical-align:middle;white-space:nowrap}td{border-bottom:1px solid #d9e2e6}th{font-size:12.5px;color:white;background:#193d54;font-weight:550}
th:first-child, td:first-child{text-align:left}tr:nth-child(even){background:#f4f7f9}
td strong{color:#006e66;font-weight:700}td.accent{background:#dff0ec}
a{color:#0a6c77;text-underline-offset:2px}figure{margin:12px 0}svg{display:block;width:100%;overflow:visible}
figcaption{margin:6px 0 8px;color:#506a7b;font-size:12.4px;line-height:1.52}
svg text{font:12px -apple-system,"PingFang SC",Arial,sans-serif;fill:#425b6e;font-variant-numeric:tabular-nums}
pre{font:11.5px/1.55 Menlo,monospace;color:#19394b;background:#f1f5f7;padding:11px;white-space:pre-wrap}
code{font:13px Menlo,monospace;color:#145e67}section.dense table{font-size:12px}section.dense td,section.dense th{padding:5px}
section.dense p{font-size:14px}section.dense h3{margin-top:14px}
@page{size:210mm 297mm;margin:0}
@media print{html{background:#fff}section{height:296.8mm;width:210mm;margin:0;box-shadow:none;break-after:page}section:last-of-type{break-after:auto}}
"""


def rich(s):
    v = html.escape(str(s))
    v = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", v)
    v = re.sub(r"\x60(.*?)\x60", r"<code>\1</code>", v)
    v = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', v)
    return v


class Document:
    def __init__(self):
        self.pages = []
        self.md = []
        self.count = 0

    def page(self, topic, title, dense=False):
        n = len(self.pages)
        self.pages.append(
            [
                f'<section id="p{n + 1}" class="{"dense" if dense else ""}"><header><span><i></i> READ　/　ASR 概率校准研究</span><span>NeMo　·　普通话与中英混合</span></header><main><div class="kicker">{topic}</div>'
            ]
        )
        self.add(
            "<{0}>{1}</{0}>".format("h1" if not n else "h2", rich(title)),
            ("# " if not n else "## ") + title + "\n\n" + topic,
        )

    def add(self, h, m):
        self.pages[-1].append(h)
        self.md.append(m)

    def h(self, s):
        self.add("<h3>" + rich(s) + "</h3>", "### " + s)

    def p(self, s, lead=False):
        self.add(f'<p class="{"lead" if lead else ""}">{rich(s)}</p>', s)

    def note(self, s, warn=False):
        self.add(f'<aside class="{"warn" if warn else ""}">{rich(s)}</aside>', "> " + s)

    def math(self, s):
        self.add(
            '<aside class="formula">' + s + "</aside>",
            '<p align="center">' + s + "</p>",
        )

    def small(self, s):
        self.add("<small>" + rich(s) + "</small>", s)

    def code(self, s):
        self.add("<pre>" + html.escape(s) + "</pre>", "~~~bash\n" + s + "\n~~~")

    def table(self, headers, rows):
        htmlrows = [
            "<table><thead><tr>"
            + "".join("<th>" + rich(c) + "</th>" for c in headers)
            + "</tr></thead><tbody>"
        ]
        m = ["|" + "|".join(headers) + "|", "|:---|" + "---:|" * (len(headers) - 1)]
        for row in rows:
            assert len(row) == len(headers)
            htmlrows.append(
                "<tr>"
                + "".join(
                    "<td"
                    + (' class="accent"' if "**" in str(c) else "")
                    + ">"
                    + rich(c)
                    + "</td>"
                    for c in row
                )
                + "</tr>"
            )
            m.append("|" + "|".join(str(v) for v in row) + "|")
        self.add("".join(htmlrows) + "</tbody></table>", "\n".join(m))

    def fig(self, svg, caption):
        self.count += 1
        text = f"图 {self.count}　" + caption
        folder = PAPER / "figures"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"fig-{self.count}.svg"
        (folder / name).write_text(svg + "\n")
        self.add(
            "<figure>" + svg + "<figcaption>" + rich(text) + "</figcaption></figure>",
            f"![图 {self.count}](figures/{name})\n\n" + text,
        )

    def write(self):
        parts = [
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=800"><title>中文 NeMo 概率校准｜九章实验报告</title><style>'
            + CSS
            + "</style><body>"
        ]
        for j, pg in enumerate(self.pages):
            parts.extend(pg)
            parts.append(
                f"</main><footer><span>统计学习课程实验　·　experiment/reflect-mi</span><span>{j + 1:02d}　/　{len(self.pages):02d}</span></footer></section>"
            )
        parts.append("</body></html>")
        (PAPER / "report.html").write_text("\n".join(parts) + "\n")
        self.md.insert(
            1,
            "[PDF 阅读版](report.pdf)　·　[离线 HTML](report.html)　·　[逐模型 CSV](metrics.csv)　·　[完整指标](results.json)　·　[复现实验](reproduce.md)",
        )
        (PAPER / "README.md").write_text("\n\n".join(self.md) + "\n")


def svg(parts, height):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 686 {height}" width="686" height="{height}"><g font-size="12" font-family="Arial, PingFang SC, sans-serif" fill="#425b6e">'
        + "".join(parts)
        + "</g></svg>"
    )


def label(x, y, s, align="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{align}">{html.escape(str(s))}</text>'


def line(x, y, x1, y1, c="#dce4e8", width=1):
    return f'<line x1="{x:.1f}" x2="{x1:.1f}" y1="{y:.1f}" y2="{y1:.1f}" stroke="{c}" stroke-width="{width}"/>'


def compare(names, series, labels, limit):
    u = []
    for i, k in enumerate(labels):
        u += [
            line(110 + i * 186, 10, 134 + i * 186, 10, COL[i], 6),
            label(143 + i * 186, 14, k),
        ]
    for x in np.linspace(0, limit, 5):
        a = 108 + 505 * x / limit
        u += [
            line(a, 29, a, 33 + len(names) * 43),
            label(a, 48 + len(names) * 43, f"{x:.0%}", "middle"),
        ]
    for j, n in enumerate(names):
        y = 51 + j * 43
        u.append(label(2, y + 1, n))
        for i, row in enumerate(series):
            h = y + 12 * i - 8
            b = 108 + 505 * row[j] / limit
            u.extend(
                [line(108, h, b, h, COL[i], 7), label(b + 5, h + 4, f"{row[j]:.1%}")]
            )
    return svg(u, 53 + len(names) * 43)


def curve(x, ys, legend, fmt=".3f"):
    arr = np.array(ys)
    low, high = arr.min(), arr.max()
    lo = low - (high - low) * 0.08
    hi = high + (high - low) * 0.08

    def px(i):
        return 68 + 588 * i / (len(x) - 1)

    def py(v):
        return 195 - 148 * (v - lo) / (hi - lo)

    u = []
    for val in np.linspace(lo, hi, 5):
        y = py(val)
        u.extend([line(62, y, 665, y), label(55, y + 4, format(val, fmt), "end")])
    for i, lab in enumerate(x):
        u.append(label(px(i), 215, lab, "middle"))
    for i, k in enumerate(legend):
        u.extend(
            [
                line(74 + i * 150, 15, 96 + i * 150, 15, COL[i], 3),
                label(101 + i * 150, 19, k),
            ]
        )
        for j, v in enumerate(ys[i]):
            if j:
                u.append(line(px(j - 1), py(ys[i][j - 1]), px(j), py(v), COL[i], 2))
            u.append(
                f'<circle cx="{px(j):.1f}" cy="{py(v):.1f}" fill="{COL[i]}" r="3"/>'
            )
    return svg(u, 224)


def scatter(z, labels):
    u = []
    for j, k in enumerate(labels):
        u.append(f'<circle cx="{12 + j * 135}" cy="10" fill="{COL[j]}" r="4"/>')
        u.append(label(21 + j * 135, 14, k))
    for j, (m, v) in enumerate(z.items()):
        offset = 6 + 344 * j
        u.append(f'<rect x="{offset}" y="28" width="328" height="212" fill="#f4f7f9"/>')
        t = v - v.min(0)
        t = t * (np.array([302, 188]) / t.max(0))
        for i in np.random.default_rng(42).permutation(len(t)):
            a, b = t[i]
            u.append(
                f'<circle cx="{offset + 13 + a:.1f}" cy="{40 + b:.1f}" r="2.1" opacity=".65" fill="{COL[i // 150]}"/>'
            )
        u.append(label(offset + 164, 258, m, "middle"))
    return svg(u, 265)


def reliability(items):
    colors = ["#b04e29", "#00746d"]
    u = [
        line(78, 11, 98, 11, colors[0], 4),
        label(108, 15, "原预测"),
        line(223, 11, 243, 11, colors[1], 4),
        label(253, 15, "再校正"),
        line(367, 11, 392, 11, "#8396a2", 2),
        label(401, 15, "理想预测 = 实际命中率"),
    ]
    for j, (name, rows, limit) in enumerate(items):
        left = 45 + j * 344
        width = 264
        height = 142

        def px(x):
            return left + x * width / limit

        def py(y):
            return 191 - height * y / limit

        u.append(label(left + width / 2, 37, name, "middle"))
        u.append(line(left, 191, px(limit), 49, "#8396a2", 1.4))
        for q in np.linspace(0, limit, 4):
            u.extend(
                [
                    line(left, py(q), px(limit), py(q)),
                    label(left - 5, py(q) + 3, f"{q:.0%}", "end"),
                    label(px(q), 209, f"{q:.0%}", "middle"),
                ]
            )
        for count, old, new, hit in rows:
            u.append(line(px(hit), py(old), px(hit), py(new), "#435769", 1.4))
            u.append(
                f'<circle cx="{px(hit):.2f}" cy="{py(old):.2f}" r="3.5" fill="#fff" stroke="{colors[0]}" stroke-width="1.8"/>'
            )
            u.append(
                f'<rect x="{px(hit) - 2.6:.2f}" y="{py(new) - 2.6:.2f}" width="5.2" height="5.2" fill="{colors[1]}"/>'
            )
    return svg(u, 220)
