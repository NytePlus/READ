# 实验目的：在同一句的受信任出处中复核有双侧锚点的单复数差异，统一重建第五路。
# Inputs | single-word disagreements | unmodified source paths
#     24 |                          1 |                      23
import hashlib
import json
import os
import resource

from audit_live24 import LIVE, prepare, read, store
from model.backends.source_number import check_number, inflection, NUMBER_PROMPT
from eval.postedit import parse


def freeze(root=LIVE):
    choices = []
    for n, ds, q, direct, check, plan in prepare():
        uid = q["id"]
        folder = root / "single/requests" / uid
        proof = read(folder / "proof.json")
        original = read(folder / "output.json")
        text = original["raw"]["generated"]
        local = root / "number/requests" / uid
        local.mkdir(parents=True, exist_ok=True)
        path = local / "output.json"
        request = inflection(text, proof["evidence"])
        key = hashlib.sha256(
            json.dumps([NUMBER_PROMPT, request, original["row_hash"]], sort_keys=True).encode()
        ).hexdigest()
        prior = LIVE / "number/requests" / uid / "output.json"
        if root != LIVE and prior.exists() and read(prior)["row_hash"] == key:
            store(path, read(prior))
        if not path.exists():
            edited, meta = check_number(text, proof["evidence"], check.key_env)
            raw = dict(original["raw"], generated=edited)
            parsed, reason = parse(q["current"], raw, "en")
            store(path, dict(id=uid, text=parsed, reason=reason, row_hash=key, meta=meta, dataset=ds))
        curr = read(path)
        assert curr["row_hash"] == key
        meta = curr.pop("meta")
        if meta:
            print(n, "checked", meta["accepted"], meta["provider_model"])
        choices.append(curr)
    assert len(choices) == 24
    store(root / "number/candidates.json", choices)


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    freeze()
