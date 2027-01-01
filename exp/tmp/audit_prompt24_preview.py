# 实验目的：核对每条生成记录，导出仅供本地查阅的新旧提示下 24 句逐字对照。
# Baseline | Items | Target positions | Previous misses | Distinct spellings missed
# prev20   |    24 |               25 |              11 |                         4
# p53      |    24 |               25 |               7 |                         3
# g11      |    24 |               25 |               9 |                         4
"""Render transcripts and actual raw replies only in the private experiment directory."""

import csv
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_prompt24_generate import BASE, GENERIC, SYSTEM, TRIALS, api, inputs, path_for

ROOT = api.ROOT
REPORT = ROOT / "report"
RECALL = ROOT.name == "context24-recall"


def read_csv(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "-", "+", "@")):
        return "'" + value
    return value


def as_csv(records):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(records[0])
    for r in records:
        writer.writerow([safe(x) for x in r.values()])
    return stream.getvalue().encode("utf-8-sig")


def check_and_collect():
    items, qs = inputs()
    summary = read_csv("summary.csv")
    control = next(s for s in summary if s["prompt"] == BASE)
    # Controls provide a paired comparison, but never compete with the new instructions.
    winner = next(s for s in summary if s["prompt"] in TRIALS)
    best = winner["prompt"]
    assert {s["prompt"] for s in summary} == {BASE, *TRIALS}
    rows = {(r["prompt"], int(r["number"])): r for r in read_csv("sentences.csv")}
    positions = read_csv("positions.csv")
    assert len(rows) == 24 * len(summary) and len(positions) == 25 * len(summary)
    replies = {}
    chosen = [BASE, *TRIALS] if RECALL else [BASE, best]
    requests = {key: [] for key in chosen}
    for s in summary:
        k = s["prompt"]
        path = path_for(k)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == s["sha256"]
        checked = api.checked(path, qs)
        assert len(checked) == 24
        for n, q in enumerate(qs, 1):
            raw = checked[q["id"]][0]
            r = rows[k, n]
            assert r["id"] == q["id"] and r["messages_sha256"] == raw["hash"]
            assert safe(q["current"]) == r["current"] and safe(raw["generated"]) == r["generated"]
            if k in chosen:
                replies[k, n] = raw["generated"]
                requests[k].append(api.gen.line({"messages": api.gen.messages(q)}))
    cards = []
    table = []
    for n, (item, q) in enumerate(zip(items, qs, strict=True), 1):
        first, last = rows[BASE, n], rows[best, n]
        assert first["reference"] == last["reference"]
        hits = [p for p in positions if int(p["number"]) == n and p["prompt"] == best]
        assert hits
        target = " / ".join(p["target"] for p in hits)
        old_ok = all(int(p["baseline"]) for p in hits)
        new_ok = all(int(p["hit"]) for p in hits)
        h = q["history"]
        current = q["current"]
        old = replies[BASE, n]
        new = replies[best, n]
        ref = last["reference"]
        cards.append(
            dict(
                n=n,
                ds=item["ds"],
                target=target,
                oldOK=old_ok,
                newOK=new_ok,
                history=h,
                current=current,
                old=old,
                new=new,
                reference=ref,
                oldErrors=int(first["errors"]),
                newErrors=int(last["errors"]),
            )
        )
        table.append(
            {
                "编号": n,
                "数据集": item["ds"],
                "前文句数": len(h.splitlines()),
                "目标（仅评分）": target,
                "上轮命中位置数": sum(int(x["baseline"]) for x in hits),
                "本轮命中位置数": sum(int(x["hit"]) for x in hits),
                "当前输入": current,
                "上轮原始输出": old,
                "本轮原始输出": new,
                "参考（仅评分）": ref,
                "上轮词错": first["errors"],
                "本轮词错": last["errors"],
                "上轮解析": first["reason"],
                "本轮解析": last["reason"],
            }
        )
    assert sum(r["上轮命中位置数"] for r in table) == int(control["hits"])
    assert sum(r["本轮命中位置数"] for r in table) == int(winner["hits"])
    cfg = dict(
        old=SYSTEM,
        new=api.PROMPTS[best],
        key=best,
        summary=winner,
        control=control,
        generic=GENERIC,
        trials=len(TRIALS),
        cards=cards,
    )
    if RECALL:
        # Each dropdown entry is one complete run. Never combine outputs from different runs.
        totals = read_csv("by-target.csv")
        assert len(totals) == 25
        for card in cards:
            counts = [r for r in totals if int(r["number"]) == card["n"]]
            assert " / ".join(r["target"] for r in counts) == card["target"]
            assert all(r["selected"] == best and int(r["trials"]) == len(TRIALS) for r in counts)
            card["counts"] = [
                dict(target=r["target"], correct=int(r["correct"]), mentioned=int(r["mentioned"]))
                for r in counts
            ]
        cfg["runs"] = []
        for score in summary:
            k = score["prompt"]
            if k == BASE:
                continue
            cases = []
            for card in cards:
                n = card["n"]
                r = rows[k, n]
                assert r["reference"] == card["reference"]
                marks = [p for p in positions if p["prompt"] == k and int(p["number"]) == n]
                assert marks and card["target"] == " / ".join(p["target"] for p in marks)
                parsed = r["edited"]
                if parsed.startswith("'") and parsed[1:].lstrip().startswith(("=", "+", "-", "@")):
                    parsed = parsed[1:]
                cases.append(
                    dict(
                        raw=replies[k, n],
                        transcript=parsed,
                        reason=r["reason"],
                        correct=all(int(p["hit"]) for p in marks),
                        errors=int(r["errors"]),
                    )
                )
            assert len(cases) == 24 and sum(x["errors"] for x in cases) == int(score["errors"])
            cfg["runs"].append(dict(system=TRIALS[k], stats=score, cases=cases))
        for n, row in enumerate(table):
            row["本轮计分转写"] = cfg["runs"][0]["cases"][n]["transcript"]
    return cfg, table, requests


def export():
    cfg, table, requests = check_and_collect()
    label = cfg["key"]
    template = (HERE.parent / "table2_fifth/prompt24-review.html").read_text()
    contents = json.dumps(cfg, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    assert template.count("__REVIEW_DATA__") == 1
    page = template.replace("__REVIEW_DATA__", contents)
    stem = "table2_recall24" if RECALL else ("table2_generic24" if GENERIC else "table2_prompt24")
    archive = {stem + ".html": page.encode(), stem + ".csv": as_csv(table)}
    for k, lines in requests.items():
        archive["requests/" + k + ".jsonl"] = ("\n".join(lines) + "\n").encode()
    archive["prompts.json"] = json.dumps({BASE: SYSTEM, **TRIALS}, ensure_ascii=False, indent=2).encode()
    reports = ["summary", "sentences", "positions", "hits", "errors"]
    if RECALL:
        reports.append("by-target")
    for k in reports:
        archive["report/" + k + ".csv"] = (REPORT / (k + ".csv")).read_bytes()
    archive["说明.txt"] = (
        f"本轮采用 {label} 整组输出。{BASE} 是上一轮结果。\n"
        "每个 requests 文件按 1 到 24 的顺序只含实际消息。前文单独放在 assistant，最后的 user 是当前句。\n"
        "HTML 可以按原来出错、仍然错误、这次修对或全部输入筛选，单击前文即可展开。\n"
        "参考和目标仅用于生成后评分。原始文本仅供受控核对，请勿公开。\n"
        + (
            "可在页面中切换完整提示组。计分转写使用原有解析，原始回复与转写不同的句子另行标出。\n"
            if RECALL
            else ""
        )
    ).encode("utf-8-sig")
    for k, v in archive.items():
        assert not re.search(
            rb"sk-[\w-]{16,}|BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|Authorization: Bearer ", v
        ), k
    archive["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in archive.items()
    ).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, payload in archive.items():
            z.writestr(zipfile.ZipInfo(name), payload, compress_type=zipfile.ZIP_DEFLATED)
    dst = ROOT / "review"
    dst.mkdir(exist_ok=True)
    archive[stem + ".zip"] = buf.getvalue()
    for ext in ("html", "csv", "zip"):
        name = stem + "." + ext
        data = archive[name]
        tmp = (dst / name).with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst / name)
        print(hashlib.sha256(data).hexdigest(), name)


if __name__ == "__main__":
    os.umask(0o077)
    if not __debug__ or "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ:
        sys.exit("Use an offline session with assertions enabled")
    export()
