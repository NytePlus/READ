# Match each original 1-best to its aligned path and isolate the information contributed by ASR rescoring.
# dataset     raw_Omni  aligned_Omni  ID_bonus  Omni_score  four_scores
# LS-clean    922       925           771       797         756
# LS-other    1822      1827          1554      1561        1477
# ASRU-test   17331     17331         14152     14155       13766
# TALCS-test  28588     28588         28033     27796       29186
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import editdistance
from exp.asr_gate import SYSTEMS, load_scores
from exp.tmp.audit_rescore_data import (
    ALL,
    ASR,
    DEV,
    EXTRA,
    OUT,
    FIXED,
    GROUPS,
    paths,
    lines,
    prepare,
    read_rows,
    lang,
    save,
    load,
    wer,
)
from exp.tmp.audit_rescore_evidence import WEIGHTS, forecast


def extract(root, ds):
    dev = ds in DEV or ds == EXTRA
    _, shards, _, _ = paths(root, ds, dev)
    folder = shards[0].parent
    tag = "_zh" if dev and lang(ds) == "zh-en" else ""
    files = [sorted(folder.glob(f"{s}{tag}.*-of-*.jsonl")) for s in SYSTEMS]
    systems = [lines(f) for f in files]
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for group in files
        for p in group
    }
    b = prepare(root, ds, dev, lang(ds), 1.0)
    raw_segments = lines(shards)
    assert all(len(s) == len(b.utts) for s in systems)
    check = ds != EXTRA
    if check:
        tables = load_scores(ASR, ds)
        with (ASR / f"{ds}.jsonl").open() as f:
            manifest = f.readlines()
        assert len(manifest) == len(b.utts)
    n = len(b.utts)
    native = np.zeros((n, 4), dtype=int)
    aligned = native.copy()
    source = native.copy()
    original = native.copy()
    cross = np.zeros((4, 4), dtype=int)
    errors = np.full((n, 5), np.inf)
    scores = np.full((n, 4, 5), -np.inf)
    pref = np.full((n, 5), -np.inf)
    lexical = np.tile(np.arange(5), (n, 1))
    equal = np.zeros(4, dtype=int)
    for i, (row, (uid, truth, base, idx, lo, hi)) in enumerate(
        zip(read_rows(ds), b.utts, strict=True)
    ):
        assert row["uid"] == uid
        texts = [s[uid]["texts"][0] for s in systems]
        seqs = [wer(t, lang(ds)) for t in texts]
        seg = raw_segments[uid]["segments"]
        original_paths = [
            wer(" ".join(q["texts"][j] for q in seg), lang(ds)) for j in range(4)
        ]
        for j, a in enumerate(original_paths):
            cross[j] += np.asarray([a == q for q in seqs])
        original[i] = [editdistance.eval(truth, y) for y in original_paths]
        native[i] = [editdistance.eval(truth, y) for y in seqs]

        def joined(path):
            tmp = base.copy()
            for k, j in enumerate(idx):
                tmp[j] = b.texts[lo + k][path[k]]
            return " ".join(filter(None, tmp))

        aligned_text = [joined(p) for p in row["paths4"]]
        vals = [wer(t, lang(ds)) for t in aligned_text]
        aligned[i] = [editdistance.eval(truth, y) for y in vals]
        equal += np.asarray([u == v for u, v in zip(seqs, vals, strict=True)])
        if not check:
            continue
        line = manifest[i]
        m = json.loads(line)
        assert m["id"] == uid and m["weight"] == FIXED[lang(ds)]
        size = len(m["texts"])
        source[i] = [m["texts"].index(t) for t in aligned_text]
        assert set([0, *source[i]]) == set(range(size))
        costs = {}
        for p in [row["base"], *row["paths4"]]:
            s = joined(p)
            cost = sum(
                r[j] + m["weight"] * lcost[j]
                for j, r, lcost in zip(p, row["r"], row["l"], strict=True)
            )
            costs[s] = min(cost, costs.get(s, np.inf))
        assert list(costs) == m["texts"] and np.allclose(
            list(costs.values()), m["reflect"], atol=1e-8, rtol=0.0
        )
        pref[i, :size] = -np.asarray(m["reflect"])
        errors[i, :size] = m["errors"]
        assert np.array_equal(errors[i, source[i]], aligned[i])
        if size > 1:
            key = hashlib.sha256(line.encode()).hexdigest()
            scores[i, :, :size] = [tables[s].pop(key) for s in SYSTEMS]
            assert np.isfinite(scores[i, :, :size]).all()
        else:
            scores[i, :, 0] = 0.0
        lexical[i, :size] = np.argsort(m["texts"])
    assert (cross.argmax(1) == np.arange(4)).all(), cross
    assert (
        aligned.sum(0).tolist()
        == load(f"provenance-{ds}.json")["aligned_system_errors"]
    )
    if check:
        assert not any(tables.values())
    np.savez_compressed(
        OUT / f"inputs-{ds}.npz",
        native=native,
        aligned=aligned,
        source=source,
        errors=errors,
        scores=scores,
        pref=pref,
        lexical=lexical,
    )
    info = dict(
        n=n,
        native=native.sum(0).tolist(),
        premerge=original.sum(0).tolist(),
        aligned=aligned.sum(0).tolist(),
        changed=(n - equal).tolist(),
        matched=cross.tolist(),
        hashes=hashes,
    )
    save(f"sources-{ds}.json", info)
    print(ds, info["native"], info["aligned"], info["changed"], flush=True)


def inputs(ds):
    return dict(np.load(OUT / f"inputs-{ds}.npz"))


def controls(z, temp, system):
    b = z["pref"]
    n = len(b)
    m = np.arange(n)
    allowed = np.isfinite(b)
    ident = z["source"][:, system]
    flag = np.where(
        allowed, np.where(np.arange(5) == ident[:, None], 0.0, -1.0), -np.inf
    )
    x = z["scores"]
    cal = (x / temp[None, :, None]).mean(1)

    def curve(a):
        order = z["lexical"]
        end = order[m, a[m[:, None], order].argmax(1)]
        return np.asarray(
            [
                z["errors"][m, forecast(b, a, w).argmax(1) if np.isfinite(w) else end]
                for w in WEIGHTS
            ],
            dtype=int,
        )

    return dict(
        raw=curve(x.mean(1)),
        identity=curve(flag),
        single=curve(x[:, system]),
        cal=curve(cal),
    )


def study():
    report = {}
    for language, (dev, test) in GROUPS.items():
        params = load("evidence.json")[language]
        temp = np.array([params["thermo"][s] for s in SYSTEMS])
        data = {n: inputs(n) for n in dev + test}
        best = int(sum(data[n]["aligned"].sum(0) for n in dev).argmin())
        assert best == int(sum(data[n]["native"].sum(0) for n in dev).argmin())
        curves = {n: controls(z, temp, best) for n, z in data.items()}
        idx = {
            key: int(sum(curves[n][key].sum(1) for n in dev).argmin())
            for key in curves[dev[0]]
        }
        assert idx["cal"] == params["by_edit"]
        stats = dict(
            system=SYSTEMS[best],
            weights={k: params["alpha"][j] for k, j in idx.items()},
            sets={},
        )
        for ds, z in data.items():
            arr = {k: curves[ds][k][j] for k, j in idx.items()}
            arr.update(native=z["native"][:, best], aligned=z["aligned"][:, best])
            rec = np.load(OUT / f"evidence-{ds}.npz")
            assert np.array_equal(arr["cal"], rec["edit"])
            assert np.array_equal(curves[ds]["raw"][-1], rec["raw_asr"])
            b = z["pref"]
            a = (z["scores"] / temp[None, :, None]).mean(1)
            post = forecast(b, a, WEIGHTS[idx["cal"]])
            orig = (np.arange(5)[None, :, None] == z["source"][:, None, :]).any(2)
            i = np.arange(len(b))
            for key, v in [("base4", b), ("mix4", post), ("oracle4", -z["errors"])]:
                arr[key] = z["errors"][i, np.where(orig, v, -np.inf).argmax(1)].astype(
                    int
                )
            assert np.array_equal(
                arr["oracle4"], np.load(OUT / f"geometry-{ds}.npz")["four"]
            )
            info = {k: int(v.sum()) for k, v in arr.items()}
            j = post.argmax(1)
            assert np.array_equal(z["errors"][i, j], arr["cal"])
            info.update(
                splice=int((~orig[:, 0]).sum()),
                kept=int((~orig[i, j]).sum()),
                options=np.bincount(np.isfinite(b).sum(1), minlength=6)[1:].tolist(),
            )
            stats["sets"][ds] = info
            np.savez_compressed(OUT / f"control-{ds}.npz", **arr, pick=j)
        report[language] = stats
        print(language, stats["system"], stats["weights"], flush=True)
    save("controls.json", report)


if __name__ == "__main__":
    if not sys.argv[2:]:
        for ds in ALL:
            extract(Path(sys.argv[1]), ds)
    study()
