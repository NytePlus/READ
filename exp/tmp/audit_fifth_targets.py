# 实验目的：按语音参考拼写核对目标词的四路覆盖、纠错召回和复选采纳，单列同形异义项。
# LS prompt C | Occurrences | Any ASR | Four | Edited | Unedited fifth | Corrected fifth
# All         |          23 |      18 |    5 |      7 |              5 |               6
# Common      |          11 |      10 |    3 |      5 |              3 |               4
# Rare        |          12 |       8 |    2 |      2 |              2 |               2
"""Read complete verified outputs. Keep utterance text and full scores on the cluster."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from audit_fifth_base import (
    PARAMS,
    RUN,
    SYSTEMS,
    TESTS,
    corpus_dir,
    costs,
    join,
    language,
    pick,
    read,
    save,
    wer,
)
from audit_fifth_generate import FORMAT
from audit_fifth_report import REPORT, TARGETS, occurrence, write_csv

METHODS = (
    "official",
    "four",
    "edited",
    "placebo",
    "fifth",
    "freeze4",
    "edit_only",
    "read_archive",
    "read4",
    "read_placebo",
    "read5",
)
COLUMNS = (
    "n",
    "any4",
    "any5",
    *SYSTEMS,
    *METHODS,
    "post_gains",
    "post_losses",
    "gains",
    "losses",
    "post_new",
    "post_recovered",
    "post_kept",
    "vs_placebo_gains",
    "vs_placebo_losses",
)


def lexical_counts(items):
    c = Counter({k: 0 for k in COLUMNS})
    for t in items:
        h, covered = t["hits"], t["any4"]
        proposed = h["edited"] and not h["official"]
        c.update({key: h[key] for key in (*SYSTEMS, *METHODS)})
        c.update(
            n=1,
            any4=covered,
            any5=int(bool(covered or h["edited"])),
            post_gains=int(proposed),
            post_losses=int(h["official"] and not h["edited"]),
            gains=int(h["fifth"] and not h["four"]),
            losses=int(h["four"] and not h["fifth"]),
            post_new=int(proposed and not covered),
            post_recovered=int(proposed and covered),
            post_kept=int(proposed and h["fifth"]),
            vs_placebo_gains=int(h["fifth"] and not h["placebo"]),
            vs_placebo_losses=int(h["placebo"] and not h["fifth"]),
        )
        assert t["any4"] == max(h[k] for k in SYSTEMS)
    assert c["post_new"] + c["post_recovered"] == c["post_gains"]
    assert c["official"] + c["post_gains"] - c["post_losses"] == c["edited"]
    assert c["four"] + c["gains"] - c["losses"] == c["fifth"]
    assert c["placebo"] + c["vs_placebo_gains"] - c["vs_placebo_losses"] == c["fifth"]
    return dict(c)


def describe(items, utterances):
    by_word = {t: lexical_counts([x for x in items if x["target"] == t]) for t in TARGETS}
    by_word = {k: v for k, v in by_word.items() if v["n"]}
    types = {k: sum(bool(w[k]) for w in by_word.values()) for k in ("any4", "any5", *SYSTEMS, *METHODS)}
    unique = {(t["dataset"], t["id"]) for t in items}
    sentences = [utterances[k] for k in unique]
    errors = {k: sum(r["errors"][k] for r in sentences) for k in METHODS}
    loose = {k: sum(t["anywhere"][k] for t in items) for k in METHODS}
    return dict(
        total=lexical_counts(items),
        by_word=by_word,
        unique_forms=len(by_word),
        types_hit=types,
        occurrence_sentence_contains=loose,
        utterances=len(unique),
        units=sum(r["units"] for r in sentences),
        errors=errors,
    )


def source_name(branch, index):
    return SYSTEMS[index] if index < 4 else ("unedited" if branch == "placebo" else "post")


def flip_gap(seq, branch, lang, ref, item):
    """Diagnostic only: cheapest one-segment substitution that flips the aligned hit."""
    selected = [pick(s, s["losses"], lang) for s in seq]
    texts = [s["texts"][j] for s, j in zip(seq, selected, strict=True)]
    tokens = tuple(item["target"].split())
    pos = item["index"]
    hit = item["hits"][branch]

    def aligned(parts):
        return occurrence(ref, pos, tokens, wer(join(parts), lang))[0]

    assert ref[pos : pos + len(tokens)] == tokens and aligned(texts) == hit
    options = []
    for i, (s, winner) in enumerate(zip(seq, selected, strict=True)):
        choices, reads, nll = s["texts"], s["reads"], s["losses"]
        scores = costs(choices, reads, nll, lang)
        for j, text in enumerate(choices):
            if j == winner or text == texts[i]:
                continue
            if aligned([*texts[:i], text, *texts[i + 1 :]]) == hit:
                continue
            margin = scores[j] - scores[winner]
            acoustic = reads[j] - reads[winner]
            language_delta = PARAMS[0] * (nll[j] - nll[winner])
            residual = margin - acoustic - language_delta
            assert margin >= 0
            options.append((margin, i, j, winner, acoustic, language_delta, residual))
    row = [item["dataset"], item["id"], pos, item["target"], branch, hit, len(options)]
    if not options:
        return row + [""] * 7
    margin, i, j, winner, acoustic, language_delta, residual = min(options)
    return row + [
        i,
        source_name(branch, winner),
        source_name(branch, j),
        acoustic,
        language_delta,
        residual,
        margin,
    ]


GAP_COLUMNS = [
    "dataset",
    "id",
    "position",
    "target",
    "branch",
    "hit",
    "alternatives",
    "segment",
    "selected_source",
    "alternate_source",
    "delta_acoustic",
    "delta_weighted_nll",
    "delta_length_guard",
    "delta_cost",
]


def decisions(s, lang, ds, uid):
    for branch in ("four", "placebo", "fifth"):
        for i, part in enumerate(s[branch] or s["placebo"]):
            ts, nll, reads = part["texts"], part["losses"], part["reads"]
            winner = pick(part, nll, lang)
            values = costs(ts, reads, nll, lang)
            for j in range(len(ts)):
                yield [
                    ds,
                    uid,
                    branch,
                    i,
                    part["start"],
                    part["end"],
                    source_name(branch, j),
                    int(winner == j),
                    ts[j],
                    reads[j],
                    nll[j],
                    values[j],
                ]


def wanted(paths, ids):
    found = {}
    for path in paths:
        with path.open() as f:
            for row in map(json.loads, f):
                u = row["id"]
                if u in ids:
                    assert u not in found
                    found[u] = row
    assert found.keys() == ids
    return found


def main(ls_only):
    datasets = TESTS[:2] if ls_only else TESTS
    stem = "_".join(datasets) if ls_only else "all"
    report = read(REPORT / (stem + ".json"))
    assert report["prompt"] == FORMAT and set(report["splits"]) == set(datasets)
    items, utterances, table, choices, gaps = [], {}, [], [], []
    for ds in datasets:
        occ = report["splits"][ds]["targets"]
        ids = {t["id"] for t in occ}
        if not ids:
            continue
        file = ds + ".jsonl"
        refs = wanted([corpus_dir(ds) / file], ids)
        raw = wanted((RUN / "hyp").glob(ds + ".*.jsonl"), ids)
        base = wanted([RUN / "base" / file], ids)
        scores = wanted((RUN / "score").glob(ds + ".*.jsonl"), ids)
        recs = wanted([REPORT / file], ids)
        for u in sorted(ids):
            r = recs[u]
            utterances[ds, u] = r
            assert r["targets"] == [t for t in occ if t["id"] == u]
            choices.extend(decisions(scores[u], language(ds), ds, u))
            ref = wer(refs[u]["text"], language(ds))
            for t in r["targets"]:
                for b in ("four", "placebo", "fifth"):
                    seq = scores[u][b] or scores[u]["placebo"]
                    gaps.append(flip_gap(seq, b, language(ds), ref, t))
            table.append(
                [
                    ds,
                    u,
                    ", ".join(t["target"] for t in r["targets"]),
                    r["reason"],
                    refs[u]["text"],
                    *base[u]["sources"],
                    r["hyp"]["official"],
                    raw[u]["generated"],
                    *[r["hyp"][k] for k in METHODS[1:]],
                    *[r["errors"][k] for k in METHODS],
                ]
            )
        items.extend(occ)
    items.sort(key=lambda t: (t["dataset"], t["id"], t["index"]))
    ls = [t for t in items if t["dataset"].startswith("LS-")]
    relevant = [t for t in ls if not t["other_sense"]]
    # Prespecified subject groups. Dumas and zemstvos are distinct word forms.
    long_tail = {"abbe conti", "quinson", "sharduris", "wylder"}
    scopes = {
        "LibriSpeech": ls,
        "LS-intended": relevant,
        "LS-common": [t for t in ls if t["target"] not in long_tail],
        "LS-rare": [t for t in ls if t["target"] in long_tail],
        "LS-common-intended": [t for t in relevant if t["target"] not in long_tail],
    }
    if not ls_only:
        scopes["all"] = items
    result = {k: describe(v, utterances) for k, v in scopes.items()}
    assert (len(ls), len(relevant), result["LibriSpeech"]["utterances"]) == (23, 21, 22)
    assert set(result["LS-intended"]["by_word"]) == set(TARGETS)
    if not ls_only:
        assert len(items) == 25
    for label, info in result.items():
        print(label, "tokens", info["total"], "utterances", info["utterances"], "errors", info["errors"])
    save(REPORT / (stem + "-words.json"), result)
    write_csv(
        REPORT / (stem + "-words.csv"),
        ["scope", "target", *COLUMNS],
        (
            [label, word, *[x[k] for k in COLUMNS]]
            for label, info in result.items()
            for word, x in {**info["by_word"], "TOTAL": info["total"]}.items()
        ),
    )
    assert len(gaps) == 3 * len(items)
    write_csv(REPORT / (stem + "-gaps.csv"), GAP_COLUMNS, sorted(gaps))
    aligned = [*SYSTEMS, *METHODS]
    write_csv(
        REPORT / (stem + "-occurrences.csv"),
        [
            "dataset",
            "id",
            "position",
            "word",
            "other_sense",
            "any4",
            *aligned,
            *[k + "_aligned" for k in aligned],
        ],
        (
            [
                t["dataset"],
                t["id"],
                t["index"],
                t["target"],
                t["other_sense"],
                t["any4"],
                *[t["hits"][k] for k in aligned],
                *[t["forms"][k] for k in aligned],
            ]
            for t in items
        ),
    )
    write_csv(
        REPORT / (stem + "-utterances.csv"),
        [
            "dataset",
            "id",
            "targets",
            "format",
            "reference",
            *SYSTEMS,
            "official",
            "generation",
            *METHODS[1:],
            *[k + "_errors" for k in METHODS],
        ],
        table,
    )
    write_csv(
        REPORT / (stem + "-decisions.csv"),
        [
            "dataset",
            "id",
            "branch",
            "segment",
            "start",
            "end",
            "source",
            "selected",
            "text",
            "acoustic_nll",
            "language_nll",
            "cost",
        ],
        choices,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ls-only", action="store_true")
    main(p.parse_args().ls_only)
