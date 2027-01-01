# Audit edit composition, influential groups and concrete rank reversals without publishing any transcript.
# dataset     joint_edits  substitutions  insertions  deletions
# LS-clean    756          566            70          120
# LS-other    1477         1155           155         167
# ASRU-test   13766        10152          2696        918
# TALCS-test  29186        16365          3740        9081
import json
from functools import lru_cache
import numpy as np
from numba import njit
from exp.tmp.audit_rescore_data import (
    ASR,
    TEST,
    OUT,
    read_rows,
    scorer,
    load,
    save,
    lang,
    wer,
    FIXED,
)
from exp.tmp.audit_rescore_class import Risk, decision
from exp.tmp.audit_rescore_transfer import data, curve, SYSTEMS


@njit(cache=True)
def distance(ref, hyp):
    # Lexicographic minimum (edits, -substitutions), computed via an integer encoding.
    # All minimum-edit alignments have identical I-D. Count bounds by minimising S as well.
    m = len(ref)
    n = len(hyp)
    base = 1 + m + n
    vals = np.zeros(5, np.int64)
    for mode in (-1, 1):
        row = np.arange(n + 1) * base
        for i in range(m):
            diagonal = row[0]
            row[0] += base
            for j in range(n):
                old = row[j + 1]
                v = diagonal + ((base + mode) if ref[i] != hyp[j] else 0)
                row[j + 1] = min(v, base + min(old, row[j]))
                diagonal = old
        if mode == -1:
            d = (row[n] + base - 1) // base
            s = d * base - row[n]
            vals[0] = d
            vals[1] = s
            vals[2] = (d - s + n - m) // 2
            vals[3] = (d - s + m - n) // 2
        else:
            vals[4] = row[n] % base
    assert (
        vals[0] == sum(vals[1:4]) and vals[4] <= vals[1] and vals[2] - vals[3] == n - m
    )
    return vals


def stats(reference):
    vocab = {}

    def vector(tokens):
        return np.asarray(
            [vocab.setdefault(t, len(vocab)) for t in tokens], dtype=np.int64
        )

    ref = vector(reference)

    @lru_cache(None)
    def counts(hyp):
        return distance(ref, vector(hyp))

    return counts


def tails(ds, series, g):
    groups, ix = np.unique(g, return_inverse=True)
    out = {}
    for a, b in [
        ("mix", "B"),
        ("mix", "native"),
        ("single", "native"),
        ("mix", "single"),
        ("DD", "SS"),
        ("single_d", "native"),
    ]:
        if a not in series:
            continue
        d = series[a] - series[b]
        grouped = np.bincount(ix, weights=d).astype(int)
        leave = int(d.sum()) - grouped
        assert len(leave) == len(groups)
        out[a + "-" + b] = dict(
            delta=int(d.sum()),
            omit_group=[int(leave.min()), int(leave.max())],
            omit_utt=[int(d.sum() - d.max()), int(d.sum() - d.min())],
            top5_low=np.sort(d)[:5].tolist(),
            top5_high=np.sort(d)[-5:].tolist(),
        )
    for k, v in series.items():
        out[k] = dict(
            maximum=int(v.max()),
            over100=int((v >= 100).sum()),
            tail=int(v[v >= 100].sum()),
            top5=int(np.sort(v)[-5:].sum()),
        )
    return out


def analyze(ds):
    z = data(ds)
    info = load("evidence.json")[lang(ds)]
    beta = 1.0 / np.array([info["thermo"][m] for m in SYSTEMS])
    alpha = info["alpha"][info["by_edit"]]
    fixed = FIXED[lang(ds)]
    params = load("dev-choice.json")[ds]
    risk = Risk(ds)
    scores = load("summary.json")[ds]["scores"]
    c = np.load(OUT / f"control-{ds}.npz")
    systems = dict(native=c["native"], mix=c["cal"], single=c["single"], B=z["B"])
    paths = {"mix": c["pick"]}
    if ds.endswith("-test"):
        t = np.load(OUT / f"transfer-{ds}.npz")
        systems.update({k: t[k] for k in ["SS", "DD", "single_d"]})
        for loc, code in [("TALCS-test", 1), ("ASRU-test", 0)]:
            if loc != ds:
                continue
            for k in ["DD", "single_d"]:
                opt = load("transfer.json")["model"]["params"][k][code]
                ok = np.isfinite(z["pref"])
                x = (
                    np.where(ok[:, None, :], z["scores"], 0.0)
                    * np.array(opt["w"])[None, :, None]
                ).sum(1) / 4
                paths[k] = (z["pref"] + opt["alpha"] * x).argmax(1)
                assert np.array_equal(
                    curve(z, np.asarray(opt["w"]))[opt["index"]], systems[k]
                )
    methods = {
        label + "_" + fam: obj[0]
        for label, d in params.items()
        for fam, obj in d.items()
    }
    saved = {m: risk.errors(arg) for m, arg in methods.items()}
    stats_sum = {}
    example = {}
    for key in [*methods, *paths]:
        stats_sum[key] = np.zeros(5, dtype=int)
    with (ASR / f"{ds}.jsonl").open() as f:
        for i, (row, line) in enumerate(zip(read_rows(ds), f, strict=True)):
            item = json.loads(line)
            score = scorer(row)
            count = stats(row["ref"])
            for m, arg in methods.items():
                e, _, y = score(decision(row, arg))
                info_y = count(y)
                assert info_y[0] == e == saved[m][i], (ds, i, m)
                stats_sum[m] += info_y
            for m, idx in paths.items():
                y = wer(item["texts"][idx[i]], lang(ds))
                info_y = count(y)
                assert info_y[0] == systems[m][i]
                stats_sum[m] += info_y
            if (
                len(row["r"]) == 1
                and len(row["r"][0]) == len(item["texts"]) == 2
                and c["pick"][i] == 1
            ):
                r, prior = row["r"][0], row["l"][0]
                dr, dl = r[1] - r[0], prior[1] - prior[0]
                if dr > 0 and dl > 0 and row["base"] == [0]:
                    old, new = item["errors"]
                    kind = "help" if old > new else "harm"
                    if (
                        abs(new - old) == 1
                        and min(new, old) == 0
                        and kind not in example
                    ):
                        change = z["scores"][i, :, 1] - z["scores"][i, :, 0]
                        da = alpha * float(change @ beta) / 4.0
                        assert da > dr + fixed * dl
                        example[kind] = dict(
                            row=i + 1,
                            delta_R=dr,
                            delta_L=dl,
                            delta_B=dr + fixed * dl,
                            delta_seq=change.tolist(),
                            credit=da,
                            delta_mix=dr + fixed * dl - da,
                            errors=[old, new],
                        )
            score.cache_clear()
            count.cache_clear()
    out = {k: x.tolist() for k, x in stats_sum.items()}
    for key, v in out.items():
        assert v[0] == (scores[key] if key in scores else systems[key].sum())
    return dict(edits=out, illustrations=example, influence=tails(ds, systems, z["g"]))


if __name__ == "__main__":
    result = {}
    for name in TEST:
        result[name] = analyze(name)
        s = result[name]["edits"]
        print(
            name,
            s["original_constant"],
            s["domain_constant"],
            s["domain_length"],
            s["mix"],
            flush=True,
        )
        save("diagnostics.json", result)
