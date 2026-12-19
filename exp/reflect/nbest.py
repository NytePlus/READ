"""Join N-best candidates with READ and language scores for reranking."""

from __future__ import annotations

from pathlib import Path

from eval.wer import edits, words
from exp.reflect.corpus import load_manifest
from exp.reflect.results import rows_at


def load_nbest_bundle(
    run_dir: Path,
    dataset: str,
    data_root: Path,
    *,
    lm_stage: str = "lm",
    read_stage: str = "read",
    top1_weight: float = 1.0,
) -> list[dict]:
    """Load candidates in manifest order and apply the optional top-1 weight."""
    manifest = load_manifest(dataset, data_root)
    nbest = rows_at(run_dir, dataset, "nbest")
    read_rows = rows_at(run_dir, dataset, read_stage)
    if not read_rows and read_stage == "read":
        read_rows = rows_at(run_dir, dataset, "table1")
    lm_rows = rows_at(run_dir, dataset, lm_stage)
    expected = len(manifest)
    if len(nbest) != expected or len(read_rows) != expected or len(lm_rows) != expected:
        raise RuntimeError(
            f"{dataset} incomplete: expected={expected}, nbest={len(nbest)}, {read_stage}={len(read_rows)}, {lm_stage}={len(lm_rows)}"
        )
    items = []
    for row in manifest:
        uid = row["id"]
        texts = nbest[uid]["texts"]
        raw_read = read_rows[uid]["scores"]
        read_scores = [s * (top1_weight if k == 0 else 1.0) for k, s in enumerate(raw_read)]
        lm_scores = lm_rows[uid]["context_text_nll"]
        if not (len(texts) == len(read_scores) == len(lm_scores)):
            raise ValueError(f"{dataset}/{uid}: length mismatch")
        ref = nbest[uid]["reference"]
        ref_w = words(ref)
        cand_edits = [edits(ref_w, words(t)) for t in texts]
        items.append({
            "id": uid,
            "ref_len": len(ref_w),
            "texts": texts,
            "read": read_scores,
            "lm": lm_scores,
            "edits": cand_edits,
        })
    return items
