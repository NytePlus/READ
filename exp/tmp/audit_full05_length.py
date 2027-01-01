# 实验目的：用冻结的路径与分数分清空段、较短的非空转写和漏词之间的关系，不改变任何一次解码。
# ASRU, half vs full | excess deletions | nonempty shorter | longer helps | READ prefers longer among these
# 16,152 utterances  |              780 |              794 |          597 |                             587
"""Offline diagnostics only. Substitute the control's longer segment and score the whole utterance."""

import sys
from collections import Counter

import editdistance
from audit_fifth_base import LM, corpus_dir, join, language, rows, wer
from audit_fifth_report import select
from audit_full05_controls import acoustic
from audit_full05_report import REPORT, ROOT, SIZES, save
from transformers import AutoTokenizer

from model.probability.bayes05 import normalize

PAIRS = (("160", "full"), ("half", "full"), ("none", "full"), ("160", "guard5"))
FIELDS = (
    "rows segments deletions_delta errors_delta empty_before empty_after to_empty from_empty "
    "same_empty_rows same_empty_deletions_delta same_empty_errors_delta "
    "shorter_nonempty longer_helps longer_ties longer_hurts helps_and_read_prefers_long "
    "helps_read_long_fewer_tokens helps_read_long_fewer_tokens_higher_average"
).split()


def lengths(tokenizer, prefix, short, long):
    """Count the same continuation tokens as SegmentPrior.losses, including the boundary space."""

    def n(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    before = n(prefix)
    return [n(join([prefix, normalize(t)])) - before for t in (short, long)]


def audit(ds, tokenizer):
    language_code = language(ds)
    predictions = rows(*sorted((ROOT / "run").glob(ds + ".*-of-*.jsonl")))
    half = rows(ROOT / "half" / ds / "decisions.jsonl")
    counts = rows(REPORT / (ds + ".jsonl"))
    gold = rows(corpus_dir(ds) / (ds + ".jsonl"))
    assert predictions.keys() == gold.keys() == half.keys() == counts.keys()
    totals = {key: Counter() for key in PAIRS}
    for item in acoustic(ds):
        u = item["id"]
        q = counts.pop(u)
        data = item["fifth"] or item["placebo"]
        live = predictions.pop(u)["outputs"]
        reduced = half.pop(u)["segments"]
        ref = wer(gold[u]["text"], language_code)

        def error(parts):
            return editdistance.eval(ref, wer(join(parts), language_code))

        indices = {k: live[k]["indices"] for k in ("160", "full", "none")}
        indices["half"] = [s["index"] for s in reduced]
        indices["guard5"] = [select(s, language_code)[0] for s in data]
        prefixes = []
        history = []
        sizes = []
        for s in data:
            prefixes.append(join(history))
            _, previous = min(zip(s["reads"], s["texts"], strict=True))
            history.append(normalize(previous))
            sizes.append([len(wer(t, language_code)) for t in s["texts"]])
        paths = {}
        for name, path in indices.items():
            paths[name] = [s["texts"][k] for s, k in zip(data, path, strict=True)]
            assert error(paths[name]) == q["errors"][name]

        for (a, b), c in totals.items():
            dd = q["sd"][a][1] - q["sd"][b][1]
            de = q["errors"][a] - q["errors"][b]
            c.update(rows=1, segments=len(data), deletions_delta=dd, errors_delta=de)
            same_empty = True
            for i, (x, y) in enumerate(zip(indices[a], indices[b], strict=True)):
                nx, ny = sizes[i][x], sizes[i][y]
                c["empty_after"] += int(nx == 0)
                c["empty_before"] += int(ny == 0)
                if bool(nx) != bool(ny):
                    c["to_empty" if not nx else "from_empty"] += 1
                    same_empty = False
                if not 0 < nx < ny:
                    continue
                c["shorter_nonempty"] += 1
                swap = paths[a].copy()
                swap[i] = paths[b][i]
                improvement = q["errors"][a] - error(swap)
                if improvement <= 0:
                    c["longer_ties" if not improvement else "longer_hurts"] += 1
                    continue
                c["longer_helps"] += 1
                read = data[i]["reads"]
                if read[x] <= read[y]:
                    continue
                loss = reduced[i]["losses"] if a == "half" else live[a]["losses"][i]
                # The longer candidate has the lower READ cost. Only the total language cost
                # can reverse its ordering. Per-token loss below is descriptive, never used to rank.
                assert loss[x] < loss[y] and read[x] + 2.5 * loss[x] < read[y] + 2.5 * loss[y]
                c["helps_and_read_prefers_long"] += 1
                sx, sy = lengths(tokenizer, prefixes[i], paths[a][i], paths[b][i])
                if 0 < sx < sy:
                    c["helps_read_long_fewer_tokens"] += 1
                    if loss[x] / sx > loss[y] / sy:
                        c["helps_read_long_fewer_tokens_higher_average"] += 1
            if same_empty:
                c.update(same_empty_rows=1, same_empty_deletions_delta=dd, same_empty_errors_delta=de)
    assert not predictions and not half and not counts
    result = []
    for (a, b), c in totals.items():
        assert c["rows"] == SIZES[ds]
        assert c["to_empty"] - c["from_empty"] == c["empty_after"] - c["empty_before"]
        assert sum(c[k] for k in ("longer_helps", "longer_ties", "longer_hurts")) == c["shorter_nonempty"]
        result.append(dict(dataset=ds, method=a, control=b, **{k: c[k] for k in FIELDS}))
    save(ds + "-length", result)
    print("length", ds, len(result), c["rows"])


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(str(LM), local_files_only=True, use_fast=True)
    for name in sys.argv[1:]:
        if name not in SIZES:
            raise ValueError(name)
        audit(name, tokenizer)
