# 实验目的：只改系统提示，用同一份真实前文和当前转写生成 DeepSeek 的逐句输出。
# Dataset     | Prompts | Inputs per prompt | Completions | Tool calls
# Prior       |      56 |                24 |       1,344 |          0
# Generic     |      38 |                24 |         912 |          0
# Recall      |      56 |                24 |       1,344 |          0
"""One fixed instruction per run. No evaluation data or reranking in this process."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_short24 as api

# Each new series reuses one frozen control, without resending it to the gateway.
STUDIES = {
    "context24-prompts": ("context24", "prev20"),
    "context24-generic": ("context24-prompts", "p53"),
    "context24-recall": ("context24-generic", "g11"),
}
if api.gen.FORMAT != "D" or api.ROOT.name not in STUDIES:
    raise ValueError("Use FIFTH_FORMAT=D and a dedicated prompt run directory")

CONFIG = HERE.parent / "table2_fifth"
BASE_DIR, BASE = STUDIES[api.ROOT.name]
GENERIC = BASE_DIR != "context24"
if GENERIC:
    api.PROMPTS[BASE] = json.loads((CONFIG / (BASE_DIR + ".json")).read_text(encoding="utf-8"))[BASE]
SYSTEM = api.PROMPTS[BASE]
TRIALS = json.loads((CONFIG / (api.ROOT.name + ".json")).read_text(encoding="utf-8"))
if not TRIALS or api.PROMPTS.keys() & TRIALS.keys():
    raise ValueError("Use distinct trial keys, separate from earlier history controls")
if len(set(TRIALS.values()) | {SYSTEM}) != len(TRIALS) + 1 or not all(
    k.isalnum() and 0 < len(s) <= 40 and s.strip() == s and len(s.splitlines()) == 1
    for k, s in TRIALS.items()
):
    raise ValueError("Prompts must be unique, single-line and within 40 characters")
api.PROMPTS.update(TRIALS)


def inputs():
    items = api.cohort()
    qs = api.queries_for(items, "prev20")
    original = path_for(BASE)
    frozen = api.checked(original, qs)
    assert len(qs) == len(frozen) == 24
    return items, qs


def path_for(key):
    dest = api.configure("deepseek", key)
    if key == BASE:
        dest = api.ROOT.parent / BASE_DIR / dest.name
    return dest / api.FILE


def generate(keys, offline):
    from model.backends.llm_postedit import DeepSeekPostEditor

    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate trial")
    _, qs = inputs()
    for k in keys:
        dest = path_for(k)
        for q in qs:
            p = DeepSeekPostEditor(history=q["history"], system_prompt=SYSTEM).request(q["current"])
            assert p["messages"][0] == {"role": "system", "content": SYSTEM}
            p["messages"][0]["content"] = TRIALS[k]
            assert p["messages"] == api.gen.messages(q)
            candidate = DeepSeekPostEditor(history=q["history"], system_prompt=TRIALS[k])
            assert candidate.request(q["current"]) == p and "tools" not in p
        if offline:
            print("checked", k, len(TRIALS[k]), len(qs))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (dest.parent.parent / "lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            done = api.checked(dest, qs)
            if len(done) < len(qs):
                api.api(dest, qs, done)
            actual = api.checked(dest, qs)
            if len(actual) != len(qs):
                raise RuntimeError(f"Incomplete {k}, rerun only missing inputs")
            for r, _ in actual.values():
                assert r["requests"] == 1 and not r.get("searches") and not r.get("reasoning_tokens")
                assert r["provider_model"] == "deepseek-v4.1-flash-1214"
            print("complete", k, len(actual), flush=True)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Python assertions required")
    os.umask(0o077)
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sys.path.insert(0, str(HERE.parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify input messages offline")
    parser.add_argument("keys", nargs="+", choices=TRIALS)
    args = parser.parse_args()
    generate(args.keys, args.check)
