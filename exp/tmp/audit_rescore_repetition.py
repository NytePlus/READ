# Test sensitivity to degenerate 1-best repetitions using a text-only flag, fixed predictions and development refits.
# dataset    repeats   edits_in_repeats   F_vs_native_rest   local_J_vs_native_rest
# ASRU-test  1         512               -3053              -2729
# TALCS-test 2         1016               1603              -37
import sys
from pathlib import Path
import numpy as np
from exp.tmp.audit_rescore_data import (
    OUT,
    DEV,
    lang,
    read_rows,
    paths,
    wer,
    lines,
    save,
)
from exp.tmp.audit_rescore_diagnostics import stats
from exp.tmp.audit_rescore_transfer import data, MIX, TARGET, beta, curve, name
from exp.tmp.audit_rescore_eval import paired, intervals
from exp.tmp.audit_rescore_contrasts import OMNI


def audit(root, ds):
    z = data(ds)
    _, seg, _, _ = paths(root, ds, ds in DEV)
    pattern = "omni_zh.*-of-*.jsonl" if ds in DEV else "omni.*-of-*.jsonl"
    native = lines(sorted(seg[0].parent.glob(pattern)))
    flags = []
    details = []
    for i, row in enumerate(read_rows(ds)):
        y = wer(native[row["uid"]]["texts"][0], lang(ds))
        flag = len(y) >= 100 and len(set(y)) == 1
        flags.append(flag)
        if flag or z["native"][i, 3] >= 100:
            loss = stats(row["ref"])(y)
            assert loss[0] == z["native"][i, 3]
            details.append(
                dict(
                    flag=flag,
                    reference=len(row["ref"]),
                    hypothesis=len(y),
                    distinct=len(set(y)),
                    esid=loss[:4].tolist(),
                )
            )
    f = np.array(flags)
    return f, dict(
        n=len(f),
        flagged=int(f.sum()),
        reference=int(z["units"][f].sum()),
        severe=details,
    )


def refit(dev, ds, flags):
    mask = {n: ~flags[n] for n in dev}
    profiles = {n: np.load(OUT / f"profile-{n}.npz")["profile"] for n in dev}
    out = {}
    for key, chosen in [("shared", dev), ("local", [dev[TARGET.index(ds)]])]:

        def solve(drop):
            def use(n):
                return mask[n] if drop else np.ones(len(mask[n]), bool)

            common = beta(sum(profiles[n][use(n)].sum(0) for n in dev))
            own = beta(sum(profiles[n][use(n)].sum(0) for n in chosen))
            w = own * (common.sum() / own.sum())
            conf = {}
            for label, weights in [("F", w), ("J", OMNI)]:
                idx = int(
                    sum(
                        curve(data(n), weights)[:, use(n)].sum(1) for n in chosen
                    ).argmin()
                )
                v = curve(data(ds), weights)[idx]
                conf[label] = dict(
                    weights=weights.tolist(),
                    alpha=name(idx),
                    full=int(v.sum()),
                    rest=int(v[~flags[ds]].sum()),
                )
            return conf

        out[key] = {
            k: solve(drop) for k, drop in [("observed", False), ("reduced", True)]
        }
    return out


def main(root):
    out = {}
    flags = {}
    for n in [*MIX, *TARGET]:
        flags[n], out[n] = audit(root, n)
        print(n, out[n], flush=True)
    for i, n in enumerate(TARGET):
        z = data(n)
        f = flags[n]
        native = z["native"][:, 3]
        assert np.array_equal(f, native >= 100)
        models = np.load(OUT / f"transfer-{n}.npz")
        ctrl = np.load(OUT / f"control-{n}.npz")
        assert np.array_equal(ctrl["native"], native)
        v = dict(
            F=ctrl["cal"],
            J=ctrl["single"],
            local_F=models["DD"],
            local_J=models["single_d"],
        )
        out[n]["native_total"] = int(native.sum())
        out[n]["native_rest"] = int(native[~f].sum())
        out[n]["refit"] = refit(MIX, n, flags)
        for label, h in v.items():
            conf = out[n]["refit"]["local" if label.startswith("local") else "shared"][
                "observed"
            ][label[-1]]
            assert conf["full"] == h.sum() and conf["rest"] == h[~f].sum()
        out[n]["comparison"] = {}
        for key, mask in [("all", np.ones_like(f)), ("rest", ~f), ("flagged", f)]:
            groups = z["g"][mask]
            gaps = {label: h[mask] - native[mask] for label, h in v.items()}
            pairs = {label: paired(h[mask], native[mask]) for label, h in v.items()}
            if key != "flagged":
                ci = intervals(z["units"][mask], groups, gaps, 102 + i)
                for label in pairs:
                    pairs[label].update(ci[label])
            out[n]["comparison"][key] = pairs
        print(
            n,
            [
                (
                    label,
                    c["observed"]["J"]["alpha"],
                    c["reduced"]["J"]["alpha"],
                    c["reduced"]["J"]["full"],
                )
                for label, c in out[n]["refit"].items()
            ],
            flush=True,
        )
    save("repetition.json", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
