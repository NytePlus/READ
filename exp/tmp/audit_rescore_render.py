# Typeset the reviewed Markdown and regenerate both quantitative figures from the released aggregates.
# report_pages  figures  datasets
# 15            3        8
from pathlib import Path
import json
import re
from html import escape
from markdown_it import MarkdownIt

HERE = Path("docs/rescore-risk")
ROOT = "https://github.com/NytePlus/READ/blob/experiment/reflect-mi/docs/"
TEST = ["LS-clean", "LS-other", "ASRU-test", "TALCS-test"]
INK = "#163044"
ACCENT = "#116e6a"
WARM = "#9e5424"


def txt(x, y, label, c=INK, anchor="start", s=12, weight=500):
    return f'<text x="{x}" y="{y}" fill="{c}" font-size="{s}" font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>'


def box(x, y, w, h, c):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'


def fig(height, label, content):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {height}" width="680" height="{height}" '
        f'role="img" aria-label="{escape(label)}" font-family="Arial,PingFang SC,Microsoft YaHei,sans-serif">'
        + f"<title>{escape(label)}</title>"
        + "".join(content)
        + "</svg>"
    )


def headroom(result):
    c = [txt(2, 15, "可纠正错误的构成", weight=650)]
    for x, color, title in [
        (171, WARM, "全局调参"),
        (295, ACCENT, "逐句和逐段调参"),
        (487, INK, "原评分公式无法达到"),
    ]:
        c.extend([box(x, 5, 11, 11, color), txt(x + 17, 15, title)])
    for i, ds in enumerate(TEST):
        g = result["summary"][ds]["geom"]
        widths = [
            (g[k] - g[v]) / (g["bayes"] - g["full"])
            for k, v in [("bayes", "opt"), ("opt", "segment"), ("segment", "full")]
        ]
        y = 27 + 26 * i
        c.extend(
            [
                txt(2, y + 14, ds.replace("-test", "")),
                txt(137, y + 14, f"{100 * widths[0]:.2f}%", WARM, "end", 12, 600),
            ]
        )
        x = 148
        for j, (w, color) in enumerate(zip(widths, [WARM, ACCENT, INK], strict=True)):
            c.append(box(x, y, w * 530, 20, color))
            if j:
                c.append(
                    txt(
                        x + w * 265,
                        y + 14,
                        f"{100 * w:.2f}%",
                        "white",
                        "middle",
                        12,
                        600,
                    )
                )
            x += w * 530
    return fig(129, "按全局调参、逐句逐段选择和原评分不可达三部分拆分 B 减 O", c)


def curves(r):
    def xl(x):
        return 47 + 595 * (x - 0.1) / 0.9

    def yl(v):
        return 126 - 92 * v / 1.6

    c = [txt(0, 14, "相对本域最低 MER 的增量（百分点）", weight=650)]
    for v in [0, 0.4, 0.8, 1.2, 1.6]:
        c.extend(
            [
                txt(34, yl(v) + 4, f"{v:.1f}", anchor="end", s=11),
                box(46, yl(v), 596, 1, "#d8e0df"),
            ]
        )
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        c.append(txt(xl(t), 144, f"{t:.1f}", anchor="middle", s=11))
    c.append(txt(668, 144, "λ", anchor="middle", s=13))
    x = xl(0.48)
    c.extend(
        [
            f'<path d="M{x} 31V126" stroke="{INK}" stroke-dasharray="3 3"/>',
            txt(x, 27, "合并选 0.48", anchor="middle", s=11),
        ]
    )
    for i, (ds, col) in enumerate([("ASRU-dev", ACCENT), ("TALCS-dev", WARM)]):
        errors = r["surfaces"][ds]
        units = r["provenance"][ds]["units"]
        best = min(errors)
        pts = [
            (xl(lam), yl(100 * (v - best) / units))
            for lam, v in zip(r["grid"], errors, strict=True)
            if 0.1 <= lam <= 1.0
        ]
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        c.append(
            f'<polyline points="{d}" stroke="{col}" stroke-width="2.3" stroke-linejoin="round" fill="none"/>'
        )
        w = r["grid"][errors.index(best)]
        c.extend(
            [
                box(339 + 155 * i, 5, 16, 3, col),
                txt(362 + 155 * i, 11, f"{ds}  λ = {w:.2f}", col, s=11, weight=600),
                f'<circle cx="{xl(w)}" cy="126" r="4" fill="{col}"/>',
            ]
        )
    return fig(151, "两个开发集对共享权重的敏感性，横轴取原网格的 0.1 到 1.0", c)


CSS = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
html{background:#e6e9e9;color:#172d3a;font-family:Arial,"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{margin:0;word-break:normal;font-size:15.25px;line-height:1.65}
section{width:210mm;height:296.85mm;background:#fff;margin:20px auto;position:relative;padding:13.5mm 17mm 14mm;break-after:page;box-shadow:0 1px 9px #0c28321c}
section:last-of-type{break-after:auto}
header,footer{display:flex;align-items:center;justify-content:space-between;font-size:11.5px;color:#556970;line-height:1.4}
header{border-bottom:1px solid #91abae;letter-spacing:.03em;padding-bottom:10px;margin-bottom:19px}
header b{color:#12645e;letter-spacing:.13em}
footer{border-top:1px solid #aabcbc;padding-top:9px;position:absolute;left:17mm;right:17mm;bottom:10mm}
footer b{color:#213f49;font-variant-numeric:tabular-nums}
main{display:flow-root}
h1,h2,h3{margin:0;color:#102e40;line-height:1.32;font-weight:680;letter-spacing:-.015em}
h1{font-size:29px;margin-bottom:10px}h2{font-size:23px;margin-bottom:17px}
h3{font-size:17px;color:#135f5c;margin:18px 0 8px}h2+h3{margin-top:0}
p{margin:11px 0;text-align:justify;overflow-wrap:anywhere;orphans:2;widows:2}
main>:last-child{margin-bottom:0}
p:has(>a:first-child){font-size:13px;text-align:left}
a{color:#15675d;text-decoration:underline;text-underline-offset:2px}
strong{color:#102f40;font-weight:680}
blockquote{margin:15px 0;padding:4px 14px 4px 15px;background:#eff5f4;border-left:3px solid #36827b;color:#254752;font-size:.94em}
blockquote p{margin:6px 0}
table{width:100%;border-collapse:collapse;margin:13px 0;font-size:13.3px;line-height:1.41;font-variant-numeric:tabular-nums}
th,td{padding:6.5px 7px;border-bottom:1px solid #cbd7d9;vertical-align:middle;white-space:nowrap}
th{background:#eaf1f1;color:#183b49;font-weight:650;border-top:1.3px solid #729a9c}
tr:nth-child(even){background:#f8fafa}
.eq{font-family:"Times New Roman","PingFang SC",serif;font-size:17px;text-align:center;line-height:1.48;color:#112f40;background:#f3f6f7;margin:13px 0;padding:9px 8px}
sub,sup{font-size:.75em;line-height:0}
svg{width:100%;height:auto;display:block;margin:12px 0}
#p02 td,#p10 td,#p15 td{white-space:normal;text-align:left}
#p02 td:first-child,#p10 td:first-child{white-space:nowrap}
#p15 th:first-child{width:24%}
#p15 th:nth-child(2){width:38%}
#p15 td{vertical-align:top;padding:9px 8px}
.dense{font-size:14.9px;line-height:1.62}
.dense p{margin:9px 0}
.dense h3{margin-top:14px}
.dense table{font-size:13.25px;margin:11px 0}
.dense td,.dense th{padding:5.5px 6px}
.dense .eq{margin:9px 0;padding:7px 5px;font-size:16px}
#p12 td,#p12 th{font-size:12.85px;padding:6px 5px}
#p12 table:nth-of-type(2) th:last-child{white-space:normal}
#p15 .eq{font-size:16.4px}
#p10{font-size:14.55px}
#p14 .eq{font-size:15.6px}
#p12 table{font-size:13px}
@media print{html{background:white}section{margin:0;box-shadow:none}}
@media screen and (max-width:805px){section{width:100%;height:auto;min-height:0;padding:24px 5vw}footer{position:static;margin-top:20px}table{display:block;overflow:auto}td,th{font-size:13px}body{font-size:16px}.dense{font-size:15px}h1,h2{font-size:23px}}
"""


def traffic(r):
    def x(v):
        return 50 + 601 * v

    def y(v):
        return 78 - 114 * v

    parts = [txt(1, 13, "F 减 J 的错误率（百分点）", weight=650)]
    for v in [-0.2, 0, 0.2, 0.4]:
        parts.extend(
            [
                box(x(0), y(v), 601, 1, "#85959f" if not v else "#dde4e3"),
                txt(36, y(v) + 3, f"{v:.1f}", anchor="end", s=11),
            ]
        )
    for j in range(6):
        parts.append(txt(x(j / 5), 124, f"{j * 20}%", anchor="middle", s=11))
    parts.append(txt(350, 141, "ASRU 占参考单元的比例", anchor="middle", s=11))
    for j, (name, label, c) in enumerate(
        [("dev", "开发拟合", ACCENT), ("test", "测试描述", WARM)]
    ):
        d = r["value"][name]
        a, b = d["pp"]
        pos = d["proportion"]
        diff = b + pos * (a - b)
        parts.extend(
            [
                box(333 + j * 171, 6, 14, 3, c),
                txt(
                    355 + j * 171,
                    12,
                    f"{label}　分界 {d['boundary'] * 100:.2f}%",
                    c,
                    s=11.5,
                ),
                f'<path d="M{x(0)} {y(b)} L{x(1)} {y(a)}" stroke="{c}" stroke-width="2.3"/>',
                f'<circle cx="{x(pos)}" cy="{y(diff)}" r="4.1" fill="{c}"/>',
                txt(
                    x(pos) + (7 if j else -7),
                    y(diff) + (-4 if j else 15),
                    f"{label[:2]}占比 {pos * 100:.1f}%",
                    c,
                    anchor="start" if j else "end",
                    s=11.5,
                    weight=600,
                ),
            ]
        )
    return fig(
        146,
        "在域内差值固定时按 ASRU 占比换算的 F 与 J 相对风险，零线上方 J 更优，零线下方 F 更优",
        parts,
    )


def main():
    r = json.loads((HERE / "results.json").read_text())
    figures = {
        "headroom.svg": headroom(r),
        "lambda.svg": curves(r),
        "domain.svg": traffic(r),
    }
    for k, v in figures.items():
        (HERE / k).write_text(v + "\n")
    source = (HERE / "README.md").read_text().strip().split("<!-- page -->")
    assert len(source) == 15
    parser = MarkdownIt("commonmark", {"html": True}).enable("table")
    contents = []
    for i, raw in enumerate(source, 1):
        html = parser.render(raw.strip())
        for k, v in figures.items():
            html = re.sub(
                r'<p><img src="' + re.escape(k) + r'" alt="[^"]*" /></p>',
                lambda _: v,
                html,
            )
        html = re.sub(
            r'href="([^"]+)"',
            lambda a: (
                'href="'
                + ROOT
                + ("rescore-risk/" + a[1] if not a[1].startswith("../") else a[1][3:])
                + '"'
            ),
            html,
        )
        assert "<img" not in html
        cls = "dense" if i in [3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14] else ""
        header = "<header><b>REFLECT　/　TABLE 2</b><span>语音识别重打分　·　统计学习分析</span></header>"
        footer = f"<footer><span>实验分支　experiment/reflect-mi</span><b>{i:02d}　/　{len(source)}</b></footer>"
        contents.append(
            f'<section class="{cls}" id="p{i:02d}">{header}<main>{html}</main>{footer}</section>'
        )
    head = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>REFLECT 重打分的优化空间有多大？</title><style>'
        + CSS
        + "</style></head><body>"
    )
    (HERE / "report.html").write_text(head + "\n".join(contents) + "</body></html>\n")


if __name__ == "__main__":
    main()
