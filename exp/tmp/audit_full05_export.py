# 实验目的：导出不含全量转写、音频或访问密钥的逐句错误计数，复核聚合指标和检索请求去重情况。
# Full rows | sets | paired keyword positions | development positions
#     36711 |    4 |                       23 |                    25
"""Private supplement to the local playback. Nothing here performs inference."""

import csv
import hashlib
import json
import os
import re
import zipfile
from collections import Counter

from audit_full05_report import DEV, REPORT, ROOT, SIZES, digest, load, package, save


def safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "-", "+", "@")):
        return "'" + value
    return value


def write_examples():
    totals = Counter()
    ids = set()
    coins = Counter()
    dest = REPORT / "per_utterance.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = None
        for ds, n in SIZES.items():
            labels = {}
            with (ROOT / "final" / (ds + ".jsonl")).open() as src:
                for q in map(json.loads, src):
                    labels[q["id"]] = [
                        q["reason"],
                        bool(q["local_prior"]),
                        bool(q["web_prior"]),
                        q["web_status"],
                    ]
            assert len(labels) == n
            with (REPORT / (ds + ".jsonl")).open() as src:
                for r in map(json.loads, src):
                    u = r["id"]
                    assert (ds, u) not in ids
                    ids.add((ds, u))
                    reason, local, web, status = labels.pop(u)
                    record = dict(
                        dataset=ds,
                        id=safe(u),
                        group=safe(r["group"]),
                        development=int(r["development"]),
                        units=r["n"],
                        postedit=reason,
                        local=int(local),
                        web=int(web),
                        web_status=status,
                    )
                    for k, x in {**r["errors"], "oracle4": r["oracle4"], "oracle5": r["oracle5"]}.items():
                        record["errors_" + k] = x
                        totals[ds, k] += x
                    for k in ("baseline", "four", "full", "half", "160"):
                        for w, v in zip(("sub", "del", "ins"), r["sd"][k], strict=True):
                            record[w + "_" + k] = v
                    for k, v in r["tokens"].items():
                        record["tokens_" + k] = v
                    for k in ("full", "four", "baseline"):
                        record["delta_160_minus_" + k] = r["errors"]["160"] - r["errors"][k]
                    for k in ("placebo", "offline5", "no_web"):
                        record["delta_160_minus_" + k] = r["errors"]["160"] - r["errors"][k]
                    coins[ds] += r["n"]
                    record["delta_half_minus_full"] = r["errors"]["half"] - r["errors"]["full"]
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(record)
            assert not labels
    assert len(ids) == sum(SIZES.values())
    for r in load(REPORT / "metrics.csv"):
        assert totals[r["dataset"], r["method"]] == r["errors"]
        assert coins[r["dataset"]] == r["units"]
    return dest


def verify_client():
    tasks = set()
    replies = set()
    public = Counter()
    for p in sorted((ROOT / "web").glob("terms*.jsonl")):
        with p.open() as fresh:
            for r in map(json.loads, fresh):
                assert {"key", "query"} == set(r) and r["key"] not in tasks
                assert hashlib.sha256(r["query"].encode()).hexdigest() == r["key"]
                tasks.add(r["key"])
    for p in sorted((ROOT / "web").glob("hits*.jsonl")):
        with p.open() as cached:
            for r in map(json.loads, cached):
                assert r["key"] not in replies
                assert r["status"] in ("ok", "empty", "error", "restricted", "blocked")
                assert ("at" in r) == (r["status"] in ("ok", "empty", "error"))
                public[r["status"]] += 1
                replies.add(r["key"])
    used = set()
    approved = 0
    for ds in SIZES:
        with (ROOT / "term" / (ds + ".jsonl")).open() as f:
            for r in map(json.loads, f):
                if "token" in r:
                    used.add(r["token"])
                    approved += 1
    assert used == tasks == replies
    assert approved >= len(tasks)
    info = dict(
        planned=approved,
        distinct=len(tasks),
        sent=public["ok"] + public["empty"] + public["error"],
        blocked=public["blocked"],
        restricted=public["restricted"],
        ok=public["ok"],
        empty=public["empty"],
        error=public["error"],
    )
    save("web", [info])
    print("DDGS", info)
    return info


README = """四套全量与 25 个关键词位置

先看 overview.csv。*_pct 是错误率的百分数，delta_pp 是 160 减去不裁剪的百分点差，负数表示错误减少。英文 LS 用 WER。ASRU 与 TALCS 按汉字和拉丁词计算 MER。两种单位分开统计。

official 为归档 Table 2，baseline 为本轮同卡复算的四路 guard6。four 为相同 0.5B 前文和 Bayes 公式的四路对照。edited 是最终 Flash 第五路，draft 是格式检查后的初稿，direct 是正常结束时未经格式检查的输出。guard5 是五路原规则对照。oracle4、oracle5 使用参考评估可达下界，不能用于预测。

其余为固定五路的上下文对照，按 READ + 2.5 × NLL 选代价最低的片段。full 无额外预算，160 是事先锁定的主方案，按英文词或汉字而非模型 token 计数。half 是补充对照，保留全部历史，只保留检索内容靠后的二分之一，向上取整。no_web 和 no_local 只移除 0.5B 看到的网页或训练库前文，Flash 候选不变。history_last 优先保留历史，history 只看历史，retrieval 只看检索，none 无额外历史或检索。

以下为观察英文初步结果后增加的诊断，均使用同一批已冻结的 Flash 输出，不改变主实验。placebo 把未经纠正的四路融合稿加为第五路，并保持与 160 相同的检索前文。guard_placebo 把相同的原稿交给 guard6。offline5 不联网，使用格式检查后的直接初稿作第五路，保留历史和训练库证据。offline5 → no_web 只改变第五路文本及其对齐，no_web → 160 只改变网页进入 LM 前文的条件。components.csv 按方法减对照列出差值、句级胜负和配对区间。

metrics.csv 是汇总。deltas.csv 是主方案减各对照的差和 10,000 次配对重抽区间。halving.csv 单列仅减半检索相对 full 的结果。context.csv 按 160 上限实际删除的内容分组。sources.csv 比较保留全部历史时加检索、保留全部检索时加历史，以及两者均加相对两者均不加的结果。所有行共用同一批第五路，反映的是 0.5B 前文变化。per_utterance.csv 的 errors_ 列是各方法的逐句编辑错数。coverage.csv 是句级状态，web.csv 是去重的公开查询数。api_calls 和 token 数仅汇总留存请求中有效返回的用量，不能作为账单。receipts.csv 记录独立模型前向核对通过的分段数与文件摘要。held.csv 为 LS 剔除重合开发句后的结果。

weights.csv 为事后诊断。它复用 160 前文和同一批分数，列出开发阶段记录的全部 29 个语言分系数。hits 只统计与开发集重合的 LS 位置，dev_minimum 是开发集八次重放中最少一次的命中数，分母 25。cuts063.csv 用原 Table 2 的 0.63 重算裁剪、历史与检索的配对差值，仍只计算 READ + λ × NLL。此文件的 primary 仍代表固定的 160 和 λ=2.5。对照均未改变主结果，不用测试集挑选系数。

length.csv 诊断漏词。method 和 control 使用同一分段。to_empty 和 from_empty 是变空或不再为空的段数。shorter_nonempty 是 method 选了更少评测单位但仍非空的段数。每次只将一段改回 control 的较长片段，整句错误下降的次数是 longer_helps。其中 READ 代价原本就更低、却被加权语言分反转的次数是 helps_and_read_prefers_long。最后两列在这一子集上继续检查较短片段是否用了更少的语言模型 token、每 token 平均 NLL 是否反而更高。检查时没有改变实际选择。这些是单段诊断次数，不能当成能同时消除的错误数。

development/ 记录 24 句开发调试样本，不用于估算独立准确率。第 21 句有两个词。两套 LS 全量实际包含 22 句共 23 个开发位置，另两句来自 SPGI-val，不属于四套全量。overlap.csv 是这些位置在全量中的实际表现。stages.csv 按对应位置标记四路原稿、Flash 直接输出、第五路定稿与 160 复选是否命中。空值代表不在四套全量内。lookups 统计同句用于回放的工具查询，第 21 句的两处共享记录，按句去重后才可加总。gaps.csv 比较整句其它片段保持不变时，只替换一个片段就能翻转命中情况的最近竞争候选。差值均按错拼代价减正确代价计算，正数支持正确片段。空值表示没有这种单段替换。segment 和 position 从 0 开始。展示序号 display_index 从 1 开始。

cross.csv 与 cross-positions.csv 是 22 句中相同 23 个位置的事后交叉对照。方法代码的三位依次代表第五路及其分段、0.5B 的历史、0.5B 的检索材料。f 取全量流程，d 取已调试开发流程。后缀 160 或 all 表示裁剪预算。history_match、retrieval_match 只在打分完毕后检查目标词是否出现在 0.5B 实收前文的历史、检索部分。按归一化文字的单词边界匹配，忽略大小写，英文所有格中的专名也计入。各组合保持原始四路、0.5B 和纯 Bayes λ=2.5。换历史或检索不会重跑 Flash。切换第五路会带入该版本的分段、READ 和共同前缀。开发材料参与调参，所有交叉结果都不计入主成绩。

压缩包不含模型密钥、原始音频、全量转写或全量参考。语音和工具调用见单独的本地演示。开发集已使用的少量原文和系统输出仅作内部核对。
"""


def export():
    network = verify_client()
    package(network)
    write_examples()
    names = "overview metrics deltas coverage held overlap context halving stages gaps cross cross-positions receipts web components sources length weights cuts063 per_utterance".split()
    contents = {n + ".csv": REPORT / (n + ".csv") for n in names}
    names = "summary crop sensitivity positions table2_bayes05_positions table2_bayes05_sentences".split()
    contents.update({"development/" + n + ".csv": DEV / (n + ".csv") for n in names})
    tmp = REPORT / "table2_bayes05.partial"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
        checks = []
        for logical, path in contents.items():
            assert path.stat().st_size and path.is_file()
            payload = path.read_bytes()
            if re.search(rb"sk-[a-zA-Z0-9_-]{16,}|[.]bashrc|Bearer [A-Za-z0-9]|/hpc_stor|/Users/", payload):
                raise ValueError("Unexpected export field")
            archive.write(path, logical)
            checks.append(f"{digest(path)}  {logical}")
        archive.writestr("README.txt", README)
        archive.writestr("checksums.sha256", "\n".join(checks) + "\n")
    with zipfile.ZipFile(tmp) as check:
        assert check.testzip() is None
        assert set(check.namelist()) == set(contents) | {"README.txt", "checksums.sha256"}
        for logical, path in contents.items():
            assert hashlib.sha256(check.read(logical)).hexdigest() == digest(path)
    out = tmp.with_suffix(".zip")
    tmp.replace(out)
    print(out.name, out.stat().st_size, digest(out))


if __name__ == "__main__":
    os.umask(0o077)
    export()
