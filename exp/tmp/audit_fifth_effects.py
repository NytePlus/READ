# 实验目的：固定原有的打分记录，分解边界与前缀、长度上限、已有片段和新增片段对五路误差的贡献。
# Primary C | Four errors | Unedited | Corrected | Net change
# English   |      35,536 |   35,534 |    35,273 |       -261
# Mixed     |      44,253 |   44,157 |    44,132 |        -25
# Meeting   |      16,267 |   16,252 |    16,262 |        +10
"""Sequential replay on fixed scores. No new generation or selection for the main result."""

import json
from collections import Counter

import editdistance
from audit_fifth_base import (
    ALI,
    MIX,
    RUN,
    TESTS,
    corpus_dir,
    costs,
    join,
    language,
    read,
    rows,
    wer,
)
from audit_fifth_report import REPORT, occurrence, write_csv

STAGES = ("geometry_prefix", "cap", "existing", "novel")
ROUTES = ("placebo", "fifth")


def best(scores, reads, texts, count):
    return min(range(count), key=lambda index: (scores[index], reads[index], texts[index]))


def stages(seq, lang):
    """Cumulatively enable the five-way cap, duplicate paths, then new texts."""
    parts = [[] for _ in STAGES]
    for s in seq:
        t, a, nll = s["texts"], s["reads"], s["losses"]
        assert len(t) == len(a) == len(nll) == 5
        four_cap = costs(t, a, nll, lang, freeze_cap=True)
        five_cap = costs(t, a, nll, lang)
        old = best(four_cap, a, t, 4)
        cap = best(five_cap, a, t, 4)
        all_five = best(five_cap, a, t, 5)
        # The fifth route can also have a different acoustic cost for an existing text.
        duplicate = wer(t[-1], lang) in {wer(v, lang) for v in t[:4]}
        allow_duplicate = all_five if duplicate else cap
        for output, i in zip(parts, (old, cap, allow_duplicate, all_five), strict=True):
            output.append(t[i])
    return [wer(join(text), lang) for text in parts]


def projection(scores, lang):
    unedited = stages(scores["placebo"], lang)
    edited = stages(scores["fifth"], lang) if scores["fifth"] else unedited
    return dict(zip(ROUTES, (unedited, edited), strict=True))


def evaluate(ds, expected):
    lang = language(ds)
    manifest = rows(corpus_dir(ds) / (ds + ".jsonl"))
    data = {}
    with (REPORT / (ds + ".jsonl")).open() as src:
        for r in map(json.loads, src):
            assert r["id"] not in data
            data[r["id"]] = (r["errors"], r["targets"])
    assert data.keys() == manifest.keys()
    tally = Counter()
    word_rows = []
    for path in sorted((RUN / "score").glob(ds + ".*-of-*.jsonl")):
        with path.open() as f:
            for scores in map(json.loads, f):
                uid = scores["id"]
                err, targets = data.pop(uid)
                paths = projection(scores, lang)
                ref = wer(manifest[uid]["text"], lang)
                tally.update(utterances=1, units=len(ref), four=err["four"])
                cache = {}
                for key, hyps in paths.items():
                    for stage, h in zip(STAGES, hyps, strict=True):
                        if h not in cache:
                            cache[h] = editdistance.eval(ref, h)
                        tally[key + "_" + stage] += cache[h]
                    assert cache[hyps[-1]] == err[key]
                for t in targets:
                    phrase = tuple(t["target"].split())
                    idx = t["index"]
                    result = [ds, uid, idx, t["target"], t["hits"]["four"]]
                    for key, hyps in paths.items():
                        result.extend(occurrence(ref, idx, phrase, h)[0] for h in hyps)
                        assert result[-1] == t["hits"][key]
                    word_rows.append(result)
    assert not data and tally["utterances"] == expected["n"] and tally["units"] == expected["units"]
    assert tally["four"] == expected["errors"]["four"]
    for key in ROUTES:
        assert tally[key + "_novel"] == expected["errors"][key]
    return tally, word_rows


def changes(t):
    effects = {}
    previous = 0
    for stage in STAGES:
        gap = t["fifth_" + stage] - t["placebo_" + stage]
        effects["net_" + stage] = gap - previous
        previous = gap
    assert sum(effects.values()) == t["fifth_novel"] - t["placebo_novel"]
    return effects


def export(root):
    report = read(REPORT / "all.json")
    assert report["prompt"] == "C"
    counts = {}
    targets = []
    for ds in TESTS:
        counts[ds], items = evaluate(ds, report["combined"][ds])
        targets.extend(items)
        print(ds, changes(counts[ds]))
    for key, names in (
        ("English", [x for x in TESTS if x not in MIX]),
        ("Mixed", [x for x in MIX if x != ALI]),
        ("LibriSpeech", TESTS[:2]),
    ):
        combined = Counter()
        for ds in names:
            combined.update(counts[ds])
        counts[key] = combined
        print(key, changes(combined))
    columns = [
        "utterances",
        "units",
        "four",
        *[r + "_" + s for r in ROUTES for s in STAGES],
        *["net_" + s for s in STAGES],
    ]
    rows_out = []
    for name, values in counts.items():
        expected = report["combined"][name]
        effects = changes(values)
        assert sum(effects.values()) == expected["contrasts"]["placebo-fifth"]["errors"]
        row = {**values, **effects}
        rows_out.append([name, *[row[k] for k in columns]])
    assert len(targets) == 25
    root.mkdir(exist_ok=True, parents=True)
    write_csv(root / "all-effects.csv", ["dataset", *columns], rows_out)
    write_csv(
        root / "all-word-effects.csv",
        ["dataset", "id", "position", "target", *columns[2 : -len(STAGES)]],
        sorted(targets),
    )


if __name__ == "__main__":
    export(RUN.parent / "release")
