# 实验目的：在完整的四路、五路 READ 对齐上用 Dev 的同一段级函数与相同前文复选。
# Corpus    | Five-way segments | Chosen from fifth | Max units | NLL weight
# LS-clean  |              7377 |              1285 |       160 |        2.5
# ASRU-test |             30780 |              2998 |       160 |        2.5
"""Reference-free GPU scoring. The optional comparison does not change the five-way path."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from audit_devfull_plan import DX, SIZES, source, line, editor
from audit_fifth_base import rows, sha
from exp.reflect_bayes05 import score
from model.probability.bayes05 import MAX_UNITS, WEIGHT, context, normalize, validate_checkpoint


def paired_four(prior, seq, prompt):
    losses = prior.losses(prompt, seq, normalize)
    path = []
    for seg, loss in zip(seq, losses, strict=True):
        assert len(loss) == len(seg["reads"]) == len(seg["texts"]) == 4

        def key(i):
            return seg["reads"][i] + WEIGHT * loss[i], seg["reads"][i], seg["texts"][i]

        path.append(min(range(4), key=key))
    text = " ".join(filter(None, (s["texts"][j] for s, j in zip(seq, path, strict=True))))
    return dict(text=text, losses=losses, indices=path)


def run(ds, rank, parts):
    from model.probability.segment_prior import SegmentPrior

    if not (0 <= rank < parts) or WEIGHT != 2.5 or MAX_UNITS != 160:
        raise ValueError("Unexpected setting")
    inputs = rows(DX / "input" / (ds + ".jsonl"))
    chosen = DX / "final" / (ds + ".jsonl")
    selections = rows(chosen)
    prompts = DX / "prompts" / (ds + ".jsonl")
    prompt_rows = rows(prompts)
    facts = source(ds)
    assert inputs.keys() == selections.keys() == prompt_rows.keys() == facts.keys()
    file = f"{ds}.{rank}-of-{parts}.jsonl"
    eligible = {u for j, u in enumerate(inputs) if j % parts == rank}
    expected = sha(chosen)
    fingerprint = sha(prompts)
    path = DX / "run" / file
    alignment = DX / "acoustic" / file
    if not alignment.is_file():
        raise ValueError("Acoustic stage not ready")
    prior = SegmentPrior(str(Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"))
    validate_checkpoint(prior.model.config)
    start = time.monotonic()
    with path.open("a+") as f, alignment.open() as stream:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f.seek(0)
        done = set()
        for row in map(json.loads, f):
            u = row["id"]
            if (
                u not in eligible
                or u in done
                or row["row_hash"] != expected
                or row["prompt_file"] != fingerprint
            ):
                raise ValueError("Unrecognized partial result")
            done.add(u)
        seen = set()
        print("resume", ds, rank, len(done), "of", len(eligible), flush=True)
        for r in map(json.loads, stream):
            u = r["id"]
            assert u in eligible and u not in seen and r["row_hash"] == expected and r["diag"]["fresh"]
            seen.add(u)
            q, c, p = facts[u], selections[u], prompt_rows[u]
            assert q["hyp"] == inputs[u]["hyp"] and c["texts"] == [r["edited"]]
            assert editor(q, provider_id=c["search_provider"]).fingerprint(q["hyp"]) == c["request_sha256"]
            prompt = context(q["history"], p["passage"])
            assert p["text"] == prompt and (p["supplement"] or p["passage"] == c["public_prior"])
            if u in done:
                continue
            seq = r["fifth"] or r["placebo"]
            five = score(prior, seq, prompt)
            assert five["context_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
            assert five["weight"] == WEIGHT and five["context_units"] <= MAX_UNITS
            four = paired_four(prior, r["four"], prompt)
            f.write(line(dict(id=u, row_hash=expected, prompt_file=fingerprint, four=four, **five)))
            done.add(u)
            if len(done) in {1, 10} or len(done) % 250 == 0:
                f.flush()
                print(ds, rank, len(done), len(eligible), round(time.monotonic() - start, 1), flush=True)
        if seen != eligible or done != eligible:
            raise ValueError("Incomplete shard")
        print("done", ds, rank, parts, len(done), expected, fingerprint, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    assert __debug__ and "GUXIAOYU_AISPEECH_AIP_KEY" not in os.environ
    p = argparse.ArgumentParser()
    p.add_argument("ds", choices=SIZES)
    p.add_argument("rank", type=int)
    p.add_argument("parts", type=int)
    run(**vars(p.parse_args()))
