# 实验目的：对照同一组消息的两次模型调用，导出本地复核用的受控逐句和逐词结果。
# Pairs | Aligned targets | Identical message hashes | Raw repairs DeepSeek / Llama
#    24 |              25 |                    24/24 |                        9 / 4
"""Export a private review copy only. Keep every output outside version control."""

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
import audit_short24 as a


def sh(data):
    return hashlib.sha256(data).hexdigest()


def read(key, subdir="report"):
    with (a.ROOT / subdir / (key + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe(x):
    return "'" + x if isinstance(x, str) and x.lstrip().startswith(("=", "-", "+", "@")) else x


def tab(rows):
    s = io.StringIO(newline="")
    writer = csv.writer(s, lineterminator="\n")
    keys = list(rows[0])
    writer.writerow(keys)
    for row in rows:
        assert list(row) == keys
        writer.writerow([safe(v) for v in row.values()])
    return s.getvalue().encode("utf-8-sig")


def main():
    if not __debug__ or "GUXIAOYU_AISPEECH_AIP_KEY" in os.environ or a.gen.FORMAT != "D":
        raise SystemExit("Use an offline context evaluation session with assertions enabled")
    os.umask(0o077)
    root = a.ROOT
    lock = json.loads((root / "selection.json").read_text())
    key = lock["winner"]
    assert key == "prev20"
    items = a.cohort()
    dsdir = a.configure("deepseek", key)
    qs = a.queries_for(items, key)
    ds = a.checked(dsdir / a.FILE, qs)
    ll = a.checked(root.parent / "context24-confirm" / ("llama-" + key) / a.FILE, qs)
    pilot = a.checked(root / ("llama-" + key) / a.FILE, qs)
    assert len(ll) == len(ds) == len(pilot) == 24
    rows = {(int(y["number"]), y["model"], y["prompt"]): y for y in read("sentences")}
    sents = [dict(number=i, generated=pilot[q["id"]][0]["generated"]) for i, q in enumerate(qs, 1)]
    assert len(sents) == 24
    hist = {int(y["number"]): y for y in read("history") if y["prompt"] == key}
    requests = []
    hashpairs = []
    compare = []
    posrows = []
    details = {
        (int(y["number"]), y["model"], y["target"]): y for y in read("positions") if y["prompt"] == key
    }
    hitrows = {
        (int(y["number"]), y["model"], y["target"]): y for y in read("mentions") if y["prompt"] == key
    }
    ranks = {int(y["number"]): y for y in read("repairs")}
    assert len(hitrows) == 50 and len(ranks) == 9
    for i, q in enumerate(qs, 1):
        u = q["id"]
        p = a.gen.messages(q)
        sha = a.gen.hash_prompt(q)
        assert sha == ds[u][0]["hash"] == ll[u][0]["hash"] == pilot[u][0]["hash"]
        assert p[-1]["role"] == "user" and p[-1]["content"] == q["current"] and p[0]["role"] == "system"
        assert hist[i]["history"] == safe(q["history"]) and (len(p) == 3) == bool(q["history"])
        if q["history"]:
            assert p[1] == dict(role="assistant", content=q["history"])
        requests.append(a.gen.line({"messages": p}))
        hashpairs.append(
            {
                "number": i,
                "deepseek": ds[u][0]["hash"],
                "llama_confirmed": ll[u][0]["hash"],
                "llama_pilot": pilot[u][0]["hash"],
            }
        )
        d = rows[i, "deepseek", key]
        l = rows[i, "llama", key]
        d0 = rows[i, "deepseek", "none"]
        l0 = rows[i, "llama", "none"]
        assert d["original"] == l["original"] == d0["original"] == l0["original"] == safe(q["current"])
        assert d["generated"] == safe(ds[u][0]["generated"]) and l["generated"] == safe(
            ll[u][0]["generated"]
        )
        assert d["reference"] == l["reference"] and d["four"] == l["four"]
        goals = [term for n, m, term in hitrows if n == i and m == "deepseek"]
        compare.append(
            {
                "编号": i,
                "数据集": d["dataset"],
                "前文句数": hist[i]["lines"],
                "目标词（仅评分）": " / ".join(goals),
                "当前句（发给模型）": q["current"],
                "DeepSeek 无前文候选": d0["edited"],
                "DeepSeek 带前文候选": d["edited"],
                "Llama 无前文候选": l0["edited"],
                "Llama 带前文候选": l["edited"],
                "DeepSeek 五路": d["fifth"],
                "Llama 五路": l["fifth"],
                "参考（仅评分）": d["reference"],
                "DeepSeek 原始回复": ds[u][0]["generated"],
                "Llama 原始回复": ll[u][0]["generated"],
                "DeepSeek 解析": d["reason"],
                "Llama 解析": l["reason"],
                "四路词错": d["four_errors"],
                "DeepSeek 候选词错": d["edited_errors"],
                "Llama 候选词错": l["edited_errors"],
                "DeepSeek 五路词错": d["fifth_errors"],
                "Llama 五路词错": l["fifth_errors"],
                "句子ID": u,
            }
        )
        for g in goals:
            hd = hitrows[i, "deepseek", g]
            hl = hitrows[i, "llama", g]
            pd = details[i, "deepseek", g]
            pl = details[i, "llama", g]
            r = ranks.get(i, {})
            if r.get("target") != g:
                r = {}
            assert bool(r) == (hd["four"] == "0" and hd["edited"] == "1")
            posrows.append(
                {
                    "编号": i,
                    "目标词（仅评分）": g,
                    "同形异义": hd["other"],
                    "至少一个原始ASR正确": hd["any4"],
                    "四路正确": hd["four"],
                    "四路拼写": pd["four_form"],
                    "DeepSeek 原错写对": hd["in_reply"] if hd["four"] == "0" else "",
                    "Llama 原错写对": hl["in_reply"] if hd["four"] == "0" else "",
                    "DeepSeek 候选拼写": pd["edited_form"],
                    "Llama 候选拼写": pl["edited_form"],
                    "DeepSeek 五路拼写": pd["fifth_form"],
                    "Llama 五路拼写": pl["fifth_form"],
                    "DeepSeek 候选正确": hd["edited"],
                    "Llama 候选正确": hl["edited"],
                    "DeepSeek 五路正确": hd["fifth"],
                    "Llama 五路正确": hl["fifth"],
                    "DeepSeek 修正片段排名": r.get("rank", ""),
                    "片段胜者": r.get("winner", ""),
                    "声学代价差": r.get("acoustic_delta", ""),
                    "加权语言代价差": r.get("weighted_lm_delta", ""),
                    "总差": r.get("total_delta", ""),
                }
            )
    assert len(posrows) == 25 and len(compare) == len(requests) == 24
    files = {
        "table2_context24_compare.csv": tab(compare),
        "table2_context24_positions.csv": tab(posrows),
        "requests.jsonl": ("\n".join(requests) + "\n").encode(),
        "message_hashes.csv": tab(hashpairs),
        "README.md": (HERE.parent / "table2_fifth/CONTEXT24.md").read_bytes(),
        "pilot/llama-prev20.csv": tab(sents),
        "selection.json": (root / "selection.json").read_bytes(),
    }
    for nm in (
        "summary",
        "errors",
        "mentions",
        "selection",
        "confirmation",
        "repairs",
        "history",
        "positions",
        "sentences",
        "decisions",
        "prompts",
    ):
        files["report/" + nm + ".csv"] = (root / "report" / (nm + ".csv")).read_bytes()
    files["阅读说明.txt"] = (
        """建议先看 table2_context24_positions.csv 的 25 个位置，然后在 table2_context24_compare.csv 按编号看 24 句。
    “原错写对”只在四路原错位置计数，其余留空。附带解释但在纠正句中写对的也计入。拼写栏为规范化对齐结果。
    requests.jsonl 按编号从第 1 行开始，每行仅含实际两模型共用的 messages。当前句和前文在不同消息。目标、参考和评分列从未放进消息。
    message_hashes.csv 给出各次保存的消息摘要。摘要取自紧凑 UTF-8 JSON 的 messages 数组，保留字段顺序与非 ASCII 字符。
    report 是锁定后报告，其中 prev20 的 Llama 来自独立复测。pilot 另存同配置的初测稿，仅用于比较。
    report/history.csv 含各配置的真实前文，report/decisions.csv 含每段候选。配置名称和计分规则详见 README.md。
    音频和密钥均未打包。含原始转写的文件用于受控复核，请勿公开发布。\n"""
    ).encode("utf-8-sig")
    for k, v in files.items():
        assert not re.search(
            rb"sk-[\w-]{16,}|BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|Authorization: Bearer ", v
        ), k
    files["SHA256SUMS"] = ("".join(sh(v) + "  " + k + "\n" for k, v in files.items())).encode()
    zipbuf = io.BytesIO()
    with zipfile.ZipFile(zipbuf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            zi = zipfile.ZipInfo(k)
            zi.external_attr = 0o600 << 16
            z.writestr(zi, v, compress_type=zipfile.ZIP_DEFLATED)
    files["table2_context24_details.zip"] = zipbuf.getvalue()
    for k in (
        "table2_context24_details.zip",
        "table2_context24_compare.csv",
        "table2_context24_positions.csv",
    ):
        v = files[k]
        dst = root / k
        if dst.exists():
            assert v == dst.read_bytes()
        else:
            with dst.open("xb") as f:
                f.write(v)
        print(sh(v), k, len(v))
    print("preview checked", len(compare), len(posrows), len(requests), len(files) - 1)


if __name__ == "__main__":
    main()
