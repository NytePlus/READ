# Consolidate development-selected, rank-preserving results, paired intervals and per-seed sensitivity.
# Unique-best test Brier unless specified. + includes candidate statistics.
# Corpus | Temperature | Score-only selection | Open selection
# AISHELL2 | 0.49997 | 0.48265 | 0.48739
# Ali | 0.64909 | 0.61186 | 0.58721
# ASRU | 0.67372 | 0.67372 | 0.66969
# TALCS | 0.71834 | 0.71763 | 0.69092
# AISHELL | 0.07006 | 0.06846 | 0.06626
import csv
import json
from pathlib import Path
import numpy as np
from exp.tmp.audit_nemo_course_data import OUT, NAMES, load, save, loss, data
from exp.tmp.audit_nemo_course_confidence import bootstrap

DOC = Path("docs/nemo-course")
SEEDS = (42, 73, 181)


def summarize(name, mode, rows):
    methods = {}
    files = {}
    for prefix in ["classic", "order", "neural", "diffusion"]:
        for extra in [0] if prefix == "order" else [0, 1]:
            seeds = SEEDS if prefix in ["neural", "diffusion"] else (42,)
            runs = []
            for seed in seeds:
                tag = f"{prefix}-{mode}-{name}"
                if prefix != "order":
                    tag += f"-{extra}-{seed}"
                vals = load(OUT / f"{tag}.json")
                runs.append(vals)
                for k, v in vals.items():
                    if seed == 42:
                        files[k] = tag
                    rows.append(
                        [
                            name,
                            mode,
                            k,
                            seed,
                            v["selected"],
                            *[
                                v[m]
                                for m in ("cv", "bs", "ece", "top_bs", "top", "flat")
                            ],
                            json.dumps(v["meta"]),
                        ]
                    )
            for k, v in runs[0].items():
                assert k not in methods
                item = methods[k] = {
                    m: v[m]
                    for m in [
                        "selected",
                        "cv",
                        "bs",
                        "ece",
                        "top_bs",
                        "top",
                        "flat",
                        "meta",
                    ]
                }
                if len(seeds) > 1:
                    item["seeds"] = [z[k]["bs"] for z in runs]
                    item["mean"] = np.mean(item["seeds"])
                    item["std"] = np.std(item["seeds"], ddof=1)
                    item["curve"] = v["grid"]
    assert len(methods) == 43
    best = min(methods, key=lambda k: methods[k]["cv"])
    score = min(
        (k for k in methods if not k.endswith("_text")), key=lambda k: methods[k]["cv"]
    )
    deep = min(
        (k for k in methods if "neural-" in files[k] or "diffusion-" in files[k]),
        key=lambda k: methods[k]["cv"],
    )
    linear = min(
        (k for k in methods if "classic-" in files[k] or "order-" in files[k]),
        key=lambda k: methods[k]["cv"],
    )
    print(name, mode, best, score, deep, linear, flush=True)
    d = data(name, "test", mode)

    def predict(k):
        with np.load(OUT / f"{files[k]}.npz") as f:
            return f[k]

    p = predict(best)
    ref = predict("temp")
    a = loss(p, d["y"])
    vs = {
        "temp": a - loss(ref, d["y"]),
        "score": a - loss(predict(score), d["y"]),
        "top_temp": (p[:, 0] - d["y"][:, 0]) ** 2 - (ref[:, 0] - d["y"][:, 0]) ** 2,
        "score_temp": loss(predict(score), d["y"]) - loss(ref, d["y"]),
        "deep_classic": loss(predict(deep), d["y"]) - loss(predict(linear), d["y"]),
    }
    ci = bootstrap(d["g"], list(vs.values()))
    compare = {
        k: dict(delta=v.mean(), ci=z) for (k, v), z in zip(vs.items(), ci, strict=True)
    }
    return dict(
        selected=best,
        score=score,
        deep=deep,
        classic=linear,
        compare=compare,
        methods=methods,
    )


def main():
    DOC.mkdir(parents=True, exist_ok=True)
    rows = []
    out = dict(
        data=load(OUT / "data.json"),
        confidence=load(OUT / "confidence.json"),
        robust=load(OUT / "robust.json"),
        geometry=load(OUT / "geometry.json"),
    )
    for k in ["learning", "stability", "ablate", "refine"]:
        out[k] = {n: load(OUT / f"{k}-{n}.json") for n in NAMES}
    for mode in ["unique", "all"]:
        out[mode] = {n: summarize(n, mode, rows) for n in NAMES}
    save(DOC / "results.json", out)
    with (DOC / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "corpus",
                "target",
                "method",
                "seed",
                "parameter",
                "dev_oof_brier",
                "test_brier",
                "top_ece",
                "top_brier",
                "mean_p1",
                "flat_share",
                "details",
            ]
        )
        writer.writerows(rows)
    assert len(rows) == 710
    print("rows", len(rows))


if __name__ == "__main__":
    main()
