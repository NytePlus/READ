# Report native character errors and held-out scalar calibration for Chinese NeMo.
# |语料|测试句|CER %|MER %|多候选句|开发 T|原始 NLL|校准 NLL|均匀 NLL|固定 T=35.48 NLL|ECE 原始 → 校准|
# |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
# |AISHELL-1|7176|0.32|0.32|4490|7.08|1.1123|0.1816|0.8239|0.3194|0.036 → 0.014|
# |AISHELL-2 iOS|5000|5.38|5.38|2506|35.48|5.6094|0.6808|0.7751|0.6808|0.481 → 0.135|
# |AliMeeting|16358|32.93|32.81|14801|398.11|40.2637|0.9407|0.9473|1.5632|0.887 → 0.295|
# |ASRU|16152|45.74|20.99|16131|1000.00|170.0704|0.9254|0.8633|4.8229|0.960 → 0.330|
# |TALCS|15000|52.32|43.79|14835|1000.00|208.5713|1.1575|1.0864|6.0804|0.977 → 0.312|
import sys
import json
import hashlib
import numpy as np
import editdistance
from utils.normalizer import wer
from exp.tmp.audit_nemo_language import pure, summary, loss
from exp.tmp.audit_aishell_score import q, lines


def units(text):
    return wer(text, "zh-en")


def cer(rows):
    total = diff = chars = errors = empty = 0
    for r in rows:
        ref = units(r["text"])
        hyp = units(r["native"])
        total += len(ref)
        diff += editdistance.eval(ref, hyp)
        chars += len("".join(ref))
        errors += editdistance.eval("".join(ref), "".join(hyp))
        empty += int(not hyp)
    return dict(
        n=len(rows),
        chars=chars,
        errors=errors,
        cer=errors / chars,
        mer=diff / total,
        empty=empty,
    )


def source(ds):
    if not ds.startswith("AISHELL"):
        return list(map(json.loads, (q / f"inputs.{ds}.jsonl").open()))
    split = ds.split("-")[1]
    h = lines(q.glob(f"nemo.?.{split}.jsonl"))
    rows = list(map(json.loads, (q / f"{split}.jsonl").open()))
    for r in rows:
        r["native"] = h.pop(r["id"])["texts"][0]
    assert not h
    return rows


def load(ds):
    extra = lines(q.glob(f"extra.*.{ds}.jsonl"))
    rows = []
    for line in (q / f"inputs.{ds}.jsonl").open():
        r = json.loads(line)
        k = len(r["texts"])
        if k < 2:
            continue
        if None in r["scores"]:
            item = extra.pop(r["id"])
            assert item["key"] == hashlib.sha256(line.encode()).hexdigest()
            it = iter(item["extra"])
            s = np.array([next(it) if v is None else v for v in r["scores"]])
            assert next(it, None) is None
        else:
            s = np.array(r["scores"])
        assert np.isfinite(s).all()
        ref = units(r["text"])
        e = np.array([editdistance.eval(ref, units(t)) for t in r["texts"]])
        g = [pure(r["text"]), 0, all(pure(t) for t in r["texts"]), len(ref), k]
        rows.append(
            (
                np.pad(s - s.max(), (0, 4 - k), constant_values=-np.inf),
                np.pad(e == e.min(), (0, 4 - k)),
                g,
            )
        )
    assert not extra
    return tuple(map(np.asarray, zip(*rows)))


def evaluate(name):
    dev, test = [load(f"{name}-{split}") for split in ("dev", "test")]
    result = {}
    for mode in ["all", "zh", "strict"]:

        def subset(z):
            mask = np.ones(len(z[0]), dtype=bool)
            if mode != "all":
                mask &= z[2][:, 0] == 1
            if mode == "strict":
                mask &= z[2][:, 2] == 1
            return tuple(i[mask] for i in z)

        a, b = subset(dev), subset(test)
        if min(len(a[0]), len(b[0])) < 100:
            continue
        grid = np.logspace(-1, 3, 81)
        t = min(grid, key=lambda v: loss(a, v).mean())
        result[mode] = dict(
            t=t,
            dev=summary(a, t),
            dev_uniform=loss(a, np.inf).mean(),
            raw=summary(b, 1),
            scaled=summary(b, t),
            uniform=loss(b, np.inf).mean(),
        )
    return result


if __name__ == "__main__":
    results = {}
    for name in sys.argv[2:]:
        item = {}
        for split in ["test", "dev"]:
            rows = source(f"{name}-{split}")
            zh = [r for r in rows if pure(r["text"])]
            item[split] = dict(full=cer(rows), zh=cer(zh) if zh else None)
            print(name, split, item[split], flush=True)
        if sys.argv[2:]:
            item["metrics"] = evaluate(name)
        results[name] = item
    if sys.argv[2:]:
        (q / "report.json").write_text(
            json.dumps(results, allow_nan=False, indent=2) + "\n"
        )
