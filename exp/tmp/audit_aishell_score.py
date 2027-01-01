# Re-score distinct four-system transcripts with one Chinese NeMo checkpoint, sharing exact cached inputs.
# Set | scored dev | scored test
# AISHELL-1 | 8608 | 4490
# AISHELL-2 | 1304 | 2506
# AliMeeting | 5849 | 14801
# ASRU | 16101 | 16131
# TALCS | 4941 | 14835
import hashlib
import json
import os
import sys
from pathlib import Path
from utils.normalizer import lm

root = Path(sys.argv[1])
q = Path(os.environ.get("AIS_OUT", "exp/results/nemo-aishell"))
x = root / ".worktrees/table2-extend-context/exp/results/table2-extension"
systems = ["nemo", "large-v3", "medium", "omni"]


def lines(paths):
    rows = {}
    for p in sorted(paths):
        for r in map(json.loads, p.open()):
            assert r["id"] not in rows
            rows[r["id"]] = r
    return rows


def build(ds):
    name, split = ds.split("-")
    ali = name == "Ali"
    ais = name == "AISHELL"
    dev = split == "dev"
    tag = "eval" if ali and dev else "test" if ali else split if ais else ds
    if ais:
        base = q
        ref = q / f"{tag}.jsonl"
        src = q
    elif ali:
        base = Path("exp/results/nemo-ali")
        ref = base / f"{tag}.jsonl"
        src = x / ("alimeeting-eval" if dev else "alimeeting")
    else:
        base = Path("exp/results/asr4")
        ref = (x / "all-dev" if dev else root) / "data" / f"{ds}.jsonl"
        src = (
            x / "all-dev/predictions"
            if dev
            else (x / "language-routing/asru-zh" if name == "ASRU" else x) / "data"
        ) / ds
    refs = lines([ref])
    hyps = {}
    for m in systems:
        glob = (
            f"{m}.*.{tag}.jsonl"
            if ais
            else f"shards/*/predictions/*/{m}_zh.*.jsonl"
            if ali
            else f"{m}{'_zh' if dev else ''}.*.jsonl"
        )
        hyps[m] = lines(src.glob(glob))
        assert hyps[m].keys() == refs.keys(), (ds, m, len(hyps[m]), len(refs))
    scores = {} if ais else lines(base.glob(f"nemo.*.{tag}.jsonl"))
    n = 0
    missing = 0
    with (q / f"inputs.{ds}.jsonl").open("w") as f:
        for line in (base / f"{tag}.jsonl").open():
            r = json.loads(line)
            uid = r["id"]
            old = {}
            if not ais and len(r["texts"]) > 1:
                row = scores.pop(uid)
                assert row["key"] == hashlib.sha256(line.encode()).hexdigest()
                old = {
                    lm(t, "zh-en").upper(): s
                    for t, s in zip(r["texts"], row["scores"], strict=True)
                }
            raw = [hyps[m][uid]["texts"][0] for m in systems]
            texts = list(dict.fromkeys(lm(t, "zh-en").upper() for t in raw))
            cache = [old.get(t) for t in texts]
            if len(texts) > 1:
                n += 1
                missing += int(None in cache)
            info = dict(
                id=uid,
                text=refs[uid]["text"],
                native=raw[0],
                texts=texts,
                scores=cache,
                audio=r["audio"],
            )
            if ali:
                info.update(start=r["start_sample"], stop=r["end_sample"])
            print(json.dumps(info, ensure_ascii=False), file=f)
    assert not scores
    print(ds, len(refs), n, missing, flush=True)


def score(datasets, rank, count):
    import soundfile as sf
    import torch
    import exp.asr_four_score as backend

    def audio(r):
        wave, sr = sf.read(
            r["audio"], start=r.get("start", 0), stop=r.get("stop"), dtype="float32"
        )
        assert sr == 16000 and wave.ndim == 1
        return torch.from_numpy(wave)

    backend.audio = audio
    run = backend.nemo_backend(root)
    with torch.inference_mode():
        for ds in datasets:
            target = q / f"extra.{rank}.{ds}.jsonl"
            seen = lines([target]) if target.exists() else {}
            rows = []
            for i, line in enumerate((q / f"inputs.{ds}.jsonl").open()):
                r = json.loads(line)
                if i % count != rank or len(r["texts"]) < 2 or None not in r["scores"]:
                    continue
                key = hashlib.sha256(line.encode()).hexdigest()
                if r["id"] in seen:
                    assert seen[r["id"]]["key"] == key
                    continue
                r["key"] = key
                r["texts"] = [t for t, s in zip(r["texts"], r["scores"]) if s is None]
                rows.append(r)
            with target.open("a") as f:
                for j in range(0, len(rows), 8):
                    group = rows[j : j + 8]
                    for r, s in zip(group, run(group, "zh"), strict=True):
                        print(
                            json.dumps(
                                dict(id=r["id"], key=r["key"], extra=s), allow_nan=False
                            ),
                            file=f,
                        )
                    f.flush()
                    if j % 800 == 0:
                        print(ds, j, len(rows), flush=True)
            print("done", ds, len(rows), flush=True)


if __name__ == "__main__":
    if sys.argv[2] == "build":
        for ds in sys.argv[3:]:
            build(ds)
    else:
        score(sys.argv[4:], int(sys.argv[2]), int(sys.argv[3]))
