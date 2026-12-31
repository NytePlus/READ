# 实验目的：对冻结的当前句和前文做一次 Flash 直接纠错对照与可选的联网核验，生成端不读评分数据。
# Dataset  | LS-clean | LS-other | SPGI-val
# Inputs   |       12 |       10 |        2
"""Prepare calls, hand validated keywords to a search client and resume with bounded hits."""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from audit_short24 import FILE, ROOT, checked, cohort, gen, queries_for  # noqa: E402
from model.backends.llm_postedit import DeepSeekPostEditor, PostEditError  # noqa: E402

DIRECT = json.loads((HERE.parent / "table2_fifth/context24-generic.json").read_text())["g11"]
CONTROL = ROOT.parent / "context24-generic/deepseek-g11" / FILE


def store(path, row):
    if path.exists():
        assert json.loads(path.read_bytes()) == row
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(row, f, ensure_ascii=False, allow_nan=False)


def inputs():
    items = cohort()
    qs = queries_for(items, "prev20")
    gen.SYSTEM_B = DIRECT
    old = checked(CONTROL, qs)
    assert len(old) == len(items) == 24
    for item, q in zip(items, qs, strict=True):
        raw = old[q["id"]][0]
        assert raw["requests"] == 1 and not raw["searches"]
        yield item["ds"], q, raw


def one(task):
    for delay in (0, 3, 8, 20):
        time.sleep(delay)
        try:
            return request(task)
        except PostEditError as err:
            if delay == 20 or not str(err).startswith(("API HTTP 5", "API HTTP 429", "Gateway failure")):
                raise
            print("transport retry", task[1]["id"], err, flush=True)


def request(task):
    ds, q, direct = task
    uid, text = q["id"], q["current"]
    editor = DeepSeekPostEditor(history=q["history"], web=args.policy)
    request = editor.fingerprint(text)
    d = ROOT / "requests" / uid
    path = d / "plan.json"
    if path.exists():
        row = json.loads(path.read_bytes())
        assert row["fingerprint"] == request
        plan = row["plan"]
    else:
        assert args.stage == "plan"
        plan = editor.plan(text)
        store(path, dict(fingerprint=request, plan=plan))
    assert plan["provider_model"].startswith("deepseek-v4.1-flash")
    key = None
    raw = plan
    if "lookup" in plan:
        query = plan["lookup"]["query"]
        key = hashlib.sha256(query.encode()).hexdigest()
        if args.stage == "resolve":
            data = json.loads((ROOT / "hits" / (key + ".json")).read_bytes())
            assert data["query"] == query
            dest = d / "response.json"
            digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            if dest.exists():
                saved = json.loads(dest.read_bytes())
                assert saved["digest"] == digest and saved["fingerprint"] == request
                raw = saved["output"]
            else:
                raw = editor.resolve(text, plan, data["hits"])
                store(dest, dict(output=raw, fingerprint=request, digest=digest))
            assert raw["provider_model"].startswith("deepseek-v4.1-flash")
    if args.stage == "resolve":
        assert "lookup" not in raw
        store(d / "outputs.json", dict(dataset=ds, id=uid, direct=direct, verify=raw, hit_key=key))
    return dict(id=uid, action=plan.get("lookup", plan.get("finish")), key=key)


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["verify", "check"], default="verify")
    parser.add_argument("stage", choices=["plan", "resolve"])
    args = parser.parse_args()
    with ThreadPoolExecutor(4) as pool:
        plans = list(pool.map(one, list(inputs())))
        store(ROOT / "calls.json", plans)
        print("queries", sum(bool(p["key"]) for p in plans))
