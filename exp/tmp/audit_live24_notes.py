# 实验目的：从原始融合稿、前文和实时检索材料生成单句背景，作为所有候选共享的 LM 前文。
# Inputs | corrections in prompt | previous sentences | notes/utterance
#     24 |                    0 |                 20 | 1
"""No candidate selection. Use the same prior to score all alternatives."""

import hashlib
import json
import os
import re
import resource
import time
from concurrent.futures import ThreadPoolExecutor

from audit_live24 import LIVE, prepare, read, store
from model.backends.llm_postedit import _answer, _result, _post, PostEditError
from model.backends.spelling import grams

NOTE = "按资料原拼写用一句英文介绍这段涉及的人物、地点或概念，勿照抄转写。"


def background(item):
    n, ds, q, _, editor, plan = item
    uid, hyp = q["id"], q["current"]
    proof = read(LIVE / "single/requests" / uid / "proof.json")
    docs = list(proof["links"].values()) or proof["evidence"][:2]
    docs = [{k: d[k] for k in ("title", "snippet")} for d in docs]
    payload = editor.request(hyp)
    for k in ("tools", "tool_choice", "parallel_tool_calls"):
        payload.pop(k, None)
    msgs = payload["messages"]
    msgs[0]["content"] = NOTE
    if docs and "lookup" in plan:
        msgs.extend(
            [
                dict(role="assistant", content="", tool_calls=[editor._verified_call(hyp, plan)]),
                dict(role="tool", tool_call_id=plan["call_id"], content=json.dumps(docs)),
            ]
        )
    elif docs:
        msgs[-1]["content"] = json.dumps(dict(utterance=hyp, sources=docs))
    sig = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    dest = LIVE / "notes" / (uid + ".json")
    if not dest.exists():
        for delay in (0, 3, 9, 20):
            time.sleep(delay)
            try:
                raw = _post(payload, editor.key_env)
                result = _result(raw, *_answer(raw))
                assert result["requested_model"] == "deepseek-flash"
                text = result["generated"].strip()
                # Discard clauses with four consecutive words copied from the input.
                sentences = re.split(r"(?<=[.!?])\s+", text)
                text = " ".join(s for s in sentences if not (grams(s) & grams(hyp)))
                if result["finish"] != "stop" or len(text) > 600 or not re.search("[A-Za-z]", text):
                    text = ""
                store(dest, dict(id=uid, key=sig, text=text, engine=result["provider_model"]))
                break
            except PostEditError as error:
                if delay == 20 or not str(error).startswith(
                    ("API HTTP 5", "API HTTP 429", "Gateway failure", "Invalid token usage")
                ):
                    raise
    result = read(dest)
    assert result["key"] == sig
    return bool(result["text"])


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    (LIVE / "notes").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(background, list(prepare())))
    print(len(results), sum(results))
