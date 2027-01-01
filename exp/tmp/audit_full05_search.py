# 实验目的：在无模型密钥的外网客户端通过现有 DDGS 接口对公开短查询只检索一次，保留时间和失败情况。
# Client | unique | restricted | searched | hits | empty | errors
# DDGS   |   1129 |        425 |      704 |  630 |    74 |      0
"""Public client. No corpus paths or model dependencies."""

import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from model.backends.live_search import SEARCH_ID, search_web

PUBLIC_TYPE = re.compile(
    r"含义|意思|语义|词义|解释|拼写|写法|拼法|怎么读|怎么写|词汇|专有|名词|单词|发音|读音|"
    r"语法|用法|术语|是什么|数学|理论|定义|概念|定理|缩写|译名|译法|翻译|说法|别称|"
    r"科学|物理|化学|心理学|文学|历史|典故|教材|学术|法律|产品|技术|编程|软件|品牌|"
    r"法语|语种|日语|英语|英文|中文|粤语|德语|课程|歌曲|小说|网络用语|俗语|成语|习语|"
    r"\b(?:definition|meaning|terms?|word|technical|phrase[s]?|usage|grammar|synonyms?|"
    r"slang|spelling|dictionary|concept|notation|course|philosophy|theory|terminology|etymology|pronunciation)\b",
    re.I,
)
NO_PRIVATE = re.compile(
    r"小[王李赵张孙刘陈杨周]|同学|老师|朋友|老师|主任|电话|姓名|微信|号码|短信|住址|宿舍|学校|"
    r"身份证|车牌|用户|密码|学号|\d{3}|(?:^| )sk-|(?:^|[ ])(?:Mr|Mrs|Miss|Dr|Sir|user|phone|email)(?: |$)",
    re.I,
)


def lookup(task):
    key, q = task["key"], task["query"]
    if set(task) != {"key", "query"} or hashlib.sha256(q.encode()).hexdigest() != key:
        raise ValueError("Mismatched query")
    if not re.fullmatch(r"(?:[^\W_]|[ '’-]){2,60}", q) or re.search(r"\d{3}|(?:^| )sk-", q, re.I):
        return dict(key=key, hits=[], status="blocked", provider=SEARCH_ID)
    if "--terms-only" in sys.argv and (NO_PRIVATE.search(q) or not PUBLIC_TYPE.search(q)):
        return dict(key=key, hits=[], status="restricted", provider=SEARCH_ID)
    stamp = datetime.now(timezone.utc).isoformat()
    try:
        hits = search_web(q)
        status = "ok" if hits else "empty"
    except OSError:
        hits = []
        status = "error"
    time.sleep(0.50)
    return dict(key=key, hits=hits, status=status, at=stamp, provider=SEARCH_ID)


if __name__ == "__main__":
    os.umask(0o077)
    src, dest = map(Path, sys.argv[1:3])
    rows = [json.loads(s) for s in src.read_text().splitlines()]
    if len(rows) != len({r["key"] for r in rows}):
        raise ValueError("Duplicate query")
    with dest.open("a+") as out, ThreadPoolExecutor(2) as pool:
        out.seek(0)
        done = [json.loads(s)["key"] for s in out]
        if done != [r["key"] for r in rows[: len(done)]]:
            raise ValueError("Wrong cache")
        for i, result in enumerate(pool.map(lookup, rows[len(done) :]), len(done) + 1):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            if i % 25 == 0 or i == len(rows):
                print(i, len(rows), flush=True)
