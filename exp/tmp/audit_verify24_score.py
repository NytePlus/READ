# 实验目的：在同一张卡上重放四路、占位五路、直接纠错和检索纠错五路，冻结声学与语言评分规则。
# Dataset  | LS-clean | LS-other | SPGI-val
# Audio    |       12 |       10 |        2
"""No references or target positions are used to propose, cut or score candidates."""

import argparse
import hashlib
import json

from audit_fifth_base import language, line, read
from audit_fifth_parse import parse
from audit_short24 import ROOT, SIZES, cohort
from audit_short24_score import Engine, score


def candidates(policy, items):
    paths = {}
    for r in items:
        q = r["q"]
        uid = q["id"]
        folder = "verify" if policy == "direct" else policy
        row = read(ROOT.parent / (folder + "24") / "requests" / uid / "outputs.json")
        assert row["dataset"] == r["ds"] and row["id"] == uid
        raw = row["direct" if policy == "direct" else "verify"]
        assert raw["requested_model"] == "deepseek-flash"
        proposal = raw["generated"]
        text, reason = parse(q["current"], raw, language(r["ds"]))
        if raw["searches"] and any(k in proposal for k in ("http://", "https://", "【")):
            text, reason = q["current"], "wrapper"
        digest = hashlib.sha256(line(raw).encode()).hexdigest()
        paths[uid] = dict(id=uid, text=text, reason=reason, row_hash=digest)
    return paths


def main(keys):
    items = cohort()
    runs = {}
    for key in keys:
        dest = ROOT / key
        dest.mkdir(parents=True, exist_ok=True)
        runs[dest] = candidates(key, items)
    engine = Engine()
    for ds in SIZES:
        inputs = {r["q"]["id"]: r["q"]["current"] for r in items if r["ds"] == ds}
        score(engine, ds, inputs, runs)
        control = {}
        for dest in runs:
            for raw in (dest / "score" / (ds + ".jsonl")).read_text().splitlines():
                result = json.loads(raw)
                anchor = result["four"], result["placebo"]
                assert control.setdefault(result["id"], anchor) == anchor
        assert control.keys() == inputs.keys()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+")
    main(parser.parse_args().keys)
