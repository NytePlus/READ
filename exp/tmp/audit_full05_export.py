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
    for ds in SIZES:
        with (ROOT / "term" / (ds + ".jsonl")).open() as f:
            for r in map(json.loads, f):
                if "token" in r:
                    used.add(r["token"])
    assert used == tasks == replies
    coverage = load(REPORT / "coverage.csv")
    assert sum(r["requests"] for r in coverage) >= len(tasks)
    info = dict(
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


README = """四套全量与 25 个关键词位置

先看 overview.csv。*_pct 是错误率的百分数，delta_pp 是 160 减去不裁剪的百分点差，负数表示错误减少。英文 LS 用 WER。ASRU 与 TALCS 按汉字和拉丁词计算 MER。两种单位分开统计。

official 为归档 Table 2，baseline 为本轮同卡复算的四路 guard6。four 为相同 0.5B 前文和 Bayes 公式的四路对照。edited 是最终 Flash 第五路，draft 是格式检查后的初稿，direct 是正常结束时未经格式检查的输出。guard5 是五路原规则对照。oracle4、oracle5 使用参考评估可达下界，不能用于预测。

其余为固定五路的上下文对照，按 READ + 2.5 × NLL 选代价最低的片段。full 无额外预算，160 是事先锁定的主方案，按英文词或汉字而非模型 token 计数。half 是补充对照，保留全部历史，只保留检索内容靠后的二分之一，向上取整。no_web 和 no_local 只移除 0.5B 看到的网页或训练库前文，Flash 候选不变。history_last 优先保留历史，history 只看历史，retrieval 只看检索，none 无额外历史或检索。

metrics.csv 是汇总。deltas.csv 是主方案减各对照的差和 10,000 次配对重抽区间。halving.csv 单列仅减半检索相对 full 的结果。context.csv 按 160 上限实际删除的内容分组。per_utterance.csv 的 errors_ 列是各方法的逐句编辑错数。coverage.csv 是句级状态，web.csv 是去重的公开查询数。api_calls 和 token 数仅汇总留存请求中有效返回的用量，不能作为账单。receipts.csv 记录独立模型前向核对通过的分段数与文件摘要。held.csv 为 LS 剔除重合开发句后的结果。

development/ 记录 24 句开发调试样本，不用于估算独立准确率。第 21 句有两个词。两套 LS 全量实际包含 22 句共 23 个开发位置，另两句来自 SPGI-val，不属于四套全量。overlap.csv 是这些位置在全量中的实际表现。gaps.csv 比较整句其它片段保持不变时，只替换一个片段就能翻转命中情况的最近竞争候选。差值均按错拼代价减正确代价计算，正数支持正确片段。空值表示没有这种单段替换。segment 和 position 从 0 开始。展示序号 display_index 从 1 开始。

压缩包不含模型密钥、原始音频、全量转写或全量参考。语音和工具调用见单独的本地演示。开发集已使用的少量原文和系统输出仅作内部核对。
"""


def export():
    package()
    verify_client()
    write_examples()
    names = "overview metrics deltas coverage held overlap context halving gaps receipts web per_utterance".split()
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
