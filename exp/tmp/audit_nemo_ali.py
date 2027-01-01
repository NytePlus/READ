# Score Mandarin AliMeeting utterances with the same NeMo and candidate pipeline as ASRU/TALCS.
# Split | meetings | total | multi | pure reference multi
# Eval 8 6457 5844 5791
# Test 20 16358 14788 14558
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
out = Path("exp/results/nemo-ali")
out.mkdir(exist_ok=True, parents=True)


def build():
    from exp.asr_gate import manifest
    from exp.table2_kl_aligned import lines

    x = root / ".worktrees/table2-extend-context/exp/results/table2-extension"
    meetings = set()
    for split in ("eval", "test"):
        ds = f"AliMeeting-{split}-near"
        base = x / ("alimeeting" if split == "test" else "alimeeting-eval")
        ref = base / "data" / f"{ds}.jsonl"
        refs = lines([ref])
        current = {r["meeting"] for r in refs.values()}
        assert not meetings.intersection(current)
        meetings.update(current)
        cache = out / f"{split}.json"
        scores = {}
        for p in sorted(base.glob(f"shards/*/cache/hyp/{ds}.json")):
            shard = json.loads(p.read_text())
            assert not scores.keys() & shard.keys()
            scores.update(shard)
        cache.write_text(json.dumps(scores))
        paths = (
            ref,
            sorted(base.glob(f"shards/*/predictions/{ds}/segments_mer_zh.*.jsonl")),
            cache,
            None,
        )
        print(ds, len(refs), len(current), len(scores), flush=True)
        with (
            patch("exp.asr_gate.paths", return_value=paths),
            patch("exp.table2_kl_aligned.paths", return_value=paths),
        ):
            rows = list(manifest(root, ds, split == "eval", "zh-en", 0.48))
        with (out / f"{split}.jsonl").open("w") as f:
            for r in rows:
                original = refs[r["id"]]
                r.update(original)
                r["audio"] = str((ref.parent / original["audio"]).resolve())
                print(json.dumps(r, ensure_ascii=False), file=f)
        print("multi", sum(len(r["texts"]) > 1 for r in rows), flush=True)


def score(rank):
    import soundfile as sf
    import torch
    import exp.asr_four_score as backend

    def audio(r):
        wave, sr = sf.read(
            r["audio"], start=r["start_sample"], stop=r["end_sample"], dtype="float32"
        )
        assert (
            sr == 16000
            and wave.ndim == 1
            and len(wave) == r["end_sample"] - r["start_sample"]
        )
        return torch.from_numpy(wave)

    run = backend.nemo_backend(root)
    with patch.object(backend, "audio", audio), torch.inference_mode():
        for split in ("eval", "test"):
            file = out / f"nemo.{rank}.{split}.jsonl"
            seen = (
                {json.loads(lin)["key"] for lin in file.open()}
                if file.exists()
                else set()
            )
            todo = []
            for i, line in enumerate((out / f"{split}.jsonl").open()):
                r = json.loads(line)
                key = hashlib.sha256(line.encode()).hexdigest()
                if i % 2 == rank and len(r["texts"]) > 1 and key not in seen:
                    todo.append((key, r))
            with file.open("a") as f:
                for j in range(0, len(todo), 8):
                    group = todo[j : j + 8]
                    scores = run([r for _, r in group], "zh")
                    for (key, r), s in zip(group, scores, strict=True):
                        print(
                            json.dumps(
                                dict(id=r["id"], key=key, scores=s), allow_nan=False
                            ),
                            file=f,
                        )
                    f.flush()
                    if j % 400 == 0:
                        print(split, j, len(todo), flush=True)
            print("done", split, flush=True)


if sys.argv[2] == "build":
    build()
else:
    score(int(sys.argv[2]))
