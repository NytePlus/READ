# 实验目的：用同一条 Flash 工具指令提出来源检索词，只导出经过校验的公开短查询。
# Utterances | prior window | maximum tool requests per utterance
#         24 |           20 | 1
from concurrent.futures import ThreadPoolExecutor
import resource
import time
import os

from audit_live24 import prepare, read, store, LIVE, DeepSeekPostEditor, PostEditError
from model.backends.public_sources import SOURCE_CHECK, source_query


def source(item):
    n, ds, q, draft, _, prev = item
    editor = DeepSeekPostEditor(web="check", system_prompt=SOURCE_CHECK, history=q["history"])
    path = LIVE / "plans" / f"{n}.json"
    hyp = q["current"]
    req = editor.fingerprint(hyp)
    if not path.exists():
        for delay in (0, 4, 9, 20):
            time.sleep(delay)
            try:
                plan = editor.plan(hyp)
                store(path, dict(key=req, plan=plan))
                break
            except PostEditError as error:
                if delay == 20 or not str(error).startswith(
                    ("API HTTP 5", "API HTTP 429", "Gateway failure")
                ):
                    raise
    data = read(path)
    assert data["key"] == req
    query = source_query(hyp, draft["generated"], prev, data["plan"])
    if not query:
        return dict(n=n, queries=[])
    return dict(n=n, queries=[[query, "archive"], [query, "general"]])


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    (LIVE / "plans").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(source, list(prepare())))
    store(LIVE / "sources.json", records)
    print(len(records), sum(len(x["queries"]) for x in records))
