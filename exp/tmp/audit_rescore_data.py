# Reconstruct the actual aligned REFLECT action space; verify historical decisions on each utterance.
# dataset     utterances  units   Bayes  READ
# LS-clean    2620        53027   814    1054
# LS-other    2939        52882   1648   2120
# ASRU-test   16152       203878  14636  16682
# TALCS-test  15000       335031  30189  32948
from pathlib import Path
import json
import sys
import hashlib
from itertools import product
from functools import lru_cache
import editdistance
import numpy as np
from exp.table2_kl_aligned import GROUPS, paths, prepare, fit_lambda, lines
from utils.normalizer import wer, lm

OUT = Path("exp/results/rescore-risk")
ASR = Path("exp/results/asr4")
LEGACY = Path("exp/results/klgate")
FIXED = {"en": 1.01, "zh-en": 0.48}
TEST = [name for _, test in GROUPS.values() for name in test]
DEV = [name for dev, _ in GROUPS.values() for name in dev]
EXTRA = "LS-dev-other"
ALL = DEV + TEST + [EXTRA]


def save(dest, o):
    path = OUT / dest
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(o, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load(src):
    return json.loads((OUT / src).read_text())


def lang(ds):
    return "en" if ds.startswith("LS-") else "zh-en"


def group(ds, uid):
    if ds.startswith("LS-"):
        return uid.split("-")[0]
    if ds.startswith("ASRU"):
        return uid[:5] if ds.endswith("-dev") else uid
    return "_".join(uid.split("_")[:2])


def build(root, ds):
    language = lang(ds)
    w = FIXED[language]
    ref, shards, cache, _ = paths(root, ds, ds in DEV or ds == EXTRA)
    sources = [ref, *shards, cache, *([ASR / f"{ds}.jsonl"] if ds != EXTRA else [])]
    hashes = {
        str(
            p.relative_to(root)
            if p.is_absolute()
            else Path(".worktrees/reflect-mi") / p
        ): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sources
    }
    b = prepare(root, ds, ds in DEV or ds == EXTRA, language, 1.0)
    raw = lines(shards)
    four = lines([ASR / f"{ds}.jsonl"]) if ds != EXTRA else dict.fromkeys(raw)
    checks = lines([LEGACY / f"{ds}.jsonl"]) if ds != EXTRA else dict.fromkeys(raw)
    assert len(b.utts) == len(raw) == len(checks) == len(four)
    stats = {
        "n": len(raw),
        "units": b.words,
        "parts": b.count,
        "disputed": len(b.texts),
        "groups": len(set(group(ds, u) for u in raw)),
        "hashes": hashes,
    }
    totals = np.zeros(4, dtype=int)
    target = OUT / f"actions-{ds}.jsonl"
    with target.open("w") as f:
        for uid, truth, base, ix, lo, hi in b.utts:
            row = raw[uid]
            # Every fixed segment has one action. Decision segments use the exact LM-normalized tie rule.
            opts = [[s] for s in base]
            reads = []
            priors = []
            lengths = []
            mapping = []
            for r, j in enumerate(ix, lo):
                ts = b.texts[r]
                opts[j] = ts
                keys = [lm(t, language) for t in ts]
                mapping.append(
                    [keys.index(lm(t, language)) for t in row["segments"][j]["texts"]]
                )
                reads.append(b.gate.r[r, : len(ts)].tolist())
                priors.append(b.gate.l[r, : len(ts)].tolist())
                lengths.append([len(wer(t, language)) for t in ts])
            paths4 = list(zip(*mapping)) if ix else [()] * 4
            p0 = tuple(
                np.argmin(b.gate.r[lo:hi] + w * b.gate.l[lo:hi], axis=1).tolist()
            )
            parts = base.copy()

            def sentence(path):
                for j, k in zip(ix, path, strict=True):
                    parts[j] = opts[j][k]
                return " ".join(filter(None, parts))

            def key(path):
                return "".join(map(str, path))

            words = [[wer(t, language) for t in options] for options in opts]
            # English normalization may cross segment boundaries. Cache every legal full sentence.
            en = {}
            if language == "en":
                for a in product(*(range(len(v)) for v in reads)):
                    en[key(a)] = wer(sentence(a), language)

            def units(path):
                y = wer(sentence(path), language)
                if language == "zh-en":
                    block = dict(zip(ix, path, strict=True))
                    check = tuple(
                        t for j, z in enumerate(words) for t in z[block.get(j, 0)]
                    )
                    assert y == check
                return y

            def error(path):
                return editdistance.eval(truth, units(path))

            history = checks.pop(uid)
            old = four.pop(uid)
            if ds == EXTRA:
                texts = list(dict.fromkeys(sentence(a) for a in [p0, *paths4]))
                old = dict(
                    texts=texts,
                    units=len(truth),
                    errors=[editdistance.eval(truth, wer(t, language)) for t in texts],
                )
                history = dict(
                    units=len(truth),
                    errors=dict(bayes=error(p0), read=error((0,) * len(ix))),
                )
            assert history["units"] == len(truth) == old["units"]
            assert old["texts"] == list(
                dict.fromkeys(sentence(a) for a in [p0, *paths4])
            )
            assert [error(p0), error((0,) * len(ix))] == [
                history["errors"]["bayes"],
                history["errors"]["read"],
            ]
            assert old["errors"] == [
                editdistance.eval(truth, wer(t, language)) for t in old["texts"]
            ]
            totals += np.array([error(a) for a in paths4])
            rec = dict(
                uid=uid,
                ref=truth,
                idx=ix,
                r=reads,
                l=priors,
                n=lengths,
                paths4=paths4,
                base=p0,
                blocks=words,
                en=en,
                frozen=[
                    min(old["errors"]),
                    old["errors"][0],
                    history["errors"]["read"],
                ],
            )
            print(
                json.dumps(
                    rec, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                file=f,
            )
    assert not checks and not four
    stats["aligned_system_errors"] = totals.tolist()
    stats["actions_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    save(f"provenance-{ds}.json", stats)
    print(ds, {k: v for k, v in stats.items() if k != "hashes"}, flush=True)


def read_rows(ds):
    path = OUT / f"actions-{ds}.jsonl"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == load(f"provenance-{ds}.json")["actions_sha256"]
    )
    with path.open() as f:
        yield from map(json.loads, f)


def scorer(row):
    ref = row["ref"]

    @lru_cache(maxsize=8192)
    def pick(path):
        if row["en"]:
            hyp = row["en"]["".join(map(str, path))]
        else:
            where = dict(zip(row["idx"], path, strict=True))
            hyp = [t for j, z in enumerate(row["blocks"]) for t in z[where.get(j, 0)]]
        return editdistance.eval(ref, hyp), len(hyp), tuple(hyp)

    return pick


if __name__ == "__main__":
    root = Path(sys.argv[1])
    OUT.mkdir(exist_ok=True, parents=True)
    for label, (dev, _) in GROUPS.items():
        w, err, grid = fit_lambda(root, dev)
        assert w == FIXED[label]
        save(f"grid-{label}.json", grid)
        print(label, w, err, flush=True)
    fit_lambda(root, [EXTRA])
    for name in sys.argv[2:] or ALL:
        build(root, name)
