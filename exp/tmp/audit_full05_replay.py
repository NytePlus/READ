# 实验目的：将全量五路分段传回生产入口，独立前向计算，核对全部主结果、分数、上下文哈希及路径。
# Primary | utterances | matched segments | candidate paths per segment
# 160     |      36711 |            82386 |                           5
import hashlib
import json
import os
import sys
from pathlib import Path

from audit_full05_draft import ROOT, SIZES, line

from eval.postedit import stage_name
from exp.reflect_bayes05 import parser, run
from model.probability.segment_prior import SegmentPrior


def replay(ds, model, weights, half=False, *, predict_only=False):
    directory = ROOT / ("half" if half else "production")
    folder = directory / ds
    folder.mkdir(exist_ok=True, parents=True)
    stage = stage_name("segments", ROOT / "final", ds)
    digest = hashlib.sha256((ROOT / "final" / (ds + ".jsonl")).read_bytes()).hexdigest()
    ids = set()
    dest = folder / (stage + ".0-of-1.jsonl")
    with dest.with_suffix(".pending").open("w") as out:
        for path in sorted((ROOT / "acoustic").glob(ds + ".*-of-*.jsonl")):
            for r in map(json.loads, path.open()):
                assert r["id"] not in ids and r["row_hash"] == digest
                ids.add(r["id"])
                seq = r["fifth"] or r["placebo"]
                out.write(
                    line(dict(id=r["id"], segments=[dict(texts=s["texts"], reads=s["reads"]) for s in seq]))
                )
    assert len(ids) == SIZES[ds]
    dest.with_suffix(".pending").replace(dest)
    pred = folder / "decisions.jsonl"
    args = parser().parse_args(
        [
            "--input",
            str(ROOT / "input" / (ds + ".jsonl")),
            "--dataset",
            ds,
            "--run-dir",
            str(directory),
            "--llm-dir",
            str(ROOT / "final"),
            "--qwen-dir",
            str(weights),
            "--hyp-history",
            *(["--halve-retrieval"] if half else []),
            "--out",
            str(pred),
        ]
    )
    if predict_only and (half or pred.exists()):
        raise ValueError("Expected fresh primary predictions")
    if not pred.exists():
        run(args, model)
    actual = {r["id"]: r for r in map(json.loads, pred.open())}
    assert actual.keys() == ids
    if predict_only:
        # Forward inference needs only frozen audio and candidates. A separate pass
        # must check against the completed score shards before issuing a receipt.
        print(ds, "predictions ready", len(ids), digest)
        return
    if half:
        print(ds, "half ready", len(ids), sum(len(r["segments"]) for r in actual.values()), digest)
        return
    segments = 0
    for path in sorted((ROOT / "run").glob(ds + ".*-of-*.jsonl")):
        for r in map(json.loads, path.open()):
            assert r["row_hash"] == digest
            u = r["id"]
            row = actual.pop(u)
            v = r["outputs"]["160"]
            assert row["texts"] == [v["text"]] and row["weight"] == r["weight"]
            assert [s["index"] for s in row["segments"]] == v["indices"]
            assert [s["losses"] for s in row["segments"]] == v["losses"]
            assert (row["context_tokens"], row["context_units"], row["context_sha256"]) == (
                v["tokens"],
                v["units"],
                v["sha"],
            )
            segments += len(row["segments"])
    assert not actual
    print(ds, "confirmed", len(ids), segments, digest)
    (folder / "receipt.json").write_text(
        line(
            dict(
                dataset=ds,
                rows=len(ids),
                segments=segments,
                inputs=digest,
                predictions=hashlib.sha256(pred.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    weights = Path(os.environ["R"]) / ".worktrees/table2-unordered/weights/Qwen2-0.5B"
    model = SegmentPrior(str(weights))
    half = sys.argv[1:2] == ["--halve-retrieval"]
    predict_only = sys.argv[1:2] == ["--predict-only"]
    for ds in sys.argv[2 if half or predict_only else 1 :]:
        if ds not in SIZES:
            raise ValueError(ds)
        replay(ds, model, weights, half, predict_only=predict_only)
