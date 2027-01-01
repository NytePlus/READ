# 实验目的：只依据输入及一次生成识别格式异常，保留原始文本以便独立复核。
# Main prompt C | Edits  | Same surface retained | Fallback (incl. blank input)
# 95,331 inputs | 11,333 |                82,937 |                        1,061
"""Parsing and routing are reference-free. No semantic spellings or answers here."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter

from audit_fifth_base import RUN, language, line, read, rows, sha
from audit_fifth_generate import hash_prompt
from utils.normalizer import contains_chinese, wer

LABEL = re.compile(r"^(?:corrected (?:current(?: line)?|transcript|text|version)|current)\s*:\s*", re.I)
WRAPPER = re.compile(
    r"^(?:here(?:'s| is| are) (?:the |your )?(?:corrected|revised|transcript)|"
    r"early transcript|earlier \(may contain errors\)|as an ai\b|note\s*:|\x60{3})",
    re.I,
)


def parse(hyp, raw, lang):
    """Return a single transcript or abstain, never choose among model samples."""
    text = raw["generated"].strip()
    if raw["finish"] != "stop":
        return hyp, "cutoff"
    if "\nCURRENT\n" in text:
        text = text.rsplit("\nCURRENT\n", 1)[1].strip()
    text = LABEL.sub("", text).strip()
    if not text:
        return hyp, "empty"
    if len(text.splitlines()) != 1 or WRAPPER.match(text):
        return hyp, "wrapper"
    if lang == "zh-en" and contains_chinese(hyp) and not contains_chinese(text):
        return hyp, "script"
    old, new = wer(hyp, lang), wer(text, lang)
    if not old or not new:
        return hyp, "empty"
    if old == new:
        return hyp, "same"
    if len(new) > max(len(old) * 2, len(old) + 5):
        return hyp, "overflow"
    return text, "edit"


def available(ds, partial=False):
    prompt_path = RUN / "prompt" / (ds + ".jsonl")
    assert read(RUN / "base" / (ds + ".meta.json"))["prompts_sha"] == sha(prompt_path)
    prompts = rows(prompt_path)
    records = {}
    files = sorted((RUN / "hyp").glob(ds + ".*-of-*.jsonl"))
    part_count = 2 if ds == "SPGI-val" else 1
    expected = {f"{ds}.{i}-of-{part_count}.jsonl" for i in range(part_count)}
    actual = {f.name for f in files}
    assert actual <= expected and (partial or expected == actual)
    for path in files:
        with path.open("rb") as src:
            for buf in src:
                if not buf.endswith(b"\n") and partial:
                    break
                raw = json.loads(buf)
                uid = raw["id"]
                q = prompts[uid]
                assert uid not in records and raw["hash"] == hash_prompt(q)
                assert raw["finish"] in {"stop", "length"} and raw["output_tokens"] <= 384
                fifth, status = parse(q["current"], raw, language(ds))
                records[uid] = dict(
                    id=uid, text=fifth, reason=status, row_hash=hashlib.sha256(buf).hexdigest()
                )
    if not partial:
        assert prompts.keys() == records.keys(), (ds, len(prompts), len(records))
    return records


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        records = available(ds)
        print(ds, len(records), dict(Counter(row["reason"] for row in records.values())))
        out = RUN / "control" / f"{ds}.post.jsonl"
        with out.with_suffix(".tmp").open("w") as f:
            for uid in sorted(records):
                f.write(line(records[uid]))
        out.with_suffix(".tmp").replace(out)
