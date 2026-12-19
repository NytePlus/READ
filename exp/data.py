"""Manifest preparation, audio iteration and sharded experiment results."""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from data.corpora import (
    DATASET_LANGUAGES,
    SAMPLE_RATE,
    _decode_audio,
    _librispeech_rows,
    _tedlium_rows,
)
from eval.wer import edits
from exp import config
from utils import normalizer
from model.audio import Audio


def prepare_dev_manifests(data_root: Path) -> dict[str, int]:
    librispeech_root = data_root / "LibriSpeech"
    tedlium_root = data_root / "TEDLIUM_release-3"
    corpora = {
        "LS-dev-clean": _librispeech_rows(librispeech_root / "dev-clean", data_root),
        "LS-dev-other": _librispeech_rows(librispeech_root / "dev-other", data_root),
        "TEDLIUM3-dev": _tedlium_rows(tedlium_root / "legacy" / "dev", data_root),
    }
    counts = {}
    for name, rows in corpora.items():
        entries = list(rows)
        if len({r["id"] for r in entries}) != len(entries):
            raise ValueError(f"{name}: duplicate utterance IDs")
        dest = data_root / f"{name}.jsonl"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=data_root, delete=False) as f:
            tmp = Path(f.name)
            try:
                for row in entries:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        counts[name] = len(entries)
    return counts


def load_manifest(dataset: str, data_root: Path) -> list[dict]:
    manifest = data_root / f"{dataset}.jsonl"
    with manifest.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_corpus(
    dataset: str,
    data_root: Path,
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    exclude_ids: set[str] | None = None,
):
    rows = load_manifest(dataset, data_root)
    last_path = None
    recording = None
    for idx, row in enumerate(rows):
        if idx % num_shards != shard_index:
            continue
        if exclude_ids and row["id"] in exclude_ids:
            continue
        path = data_root / row["audio"]
        if path != last_path:
            recording = _decode_audio(path)
            last_path = path
        waveform = recording
        if "start" in row:
            start = round(row["start"] * SAMPLE_RATE)
            end = round(row["end"] * SAMPLE_RATE)
            if 0 < end - len(recording) <= 160:
                end = len(recording)
            waveform = recording[start:end].clone()
        yield row["id"], Audio(waveform, SAMPLE_RATE), row["text"]


def rows_at(run_dir: Path, dataset: str, stage: str) -> dict[str, dict]:
    rows = {}
    for file in sorted((run_dir / dataset).glob(f"{stage}.*.jsonl")):
        with file.open(encoding="utf-8") as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"Duplicate {dataset} ID {row['id']} in {stage}")
                rows[row["id"]] = row
    return rows


@contextmanager
def shard_writer(run_dir: Path, dataset: str, stage: str, shard_index: int, num_shards: int):
    path = run_dir / dataset / f"{stage}.{shard_index}-of-{num_shards}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        seen = set()
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            seen.add(json.loads(line)["id"])

        def write(row: dict):
            stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
            stream.flush()

        yield seen, write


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
    lm_rows = rows_at(run_dir, dataset, config.context_lm_stage(dataset, lm_stage))
    expected = len(manifest)
    if len(nbest) != expected or len(read_rows) != expected or len(lm_rows) != expected:
        raise RuntimeError(
            f"{dataset} incomplete: expected={expected}, nbest={len(nbest)}, {read_stage}={len(read_rows)}, {lm_stage}={len(lm_rows)}"
        )
    language = DATASET_LANGUAGES.get(dataset, "en")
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
        ref_w = normalizer.wer(ref, language)
        cand_edits = [edits(ref_w, normalizer.wer(t, language)) for t in texts]
        items.append({
            "id": uid,
            "ref_len": len(ref_w),
            "texts": texts,
            "read": read_scores,
            "lm": lm_scores,
            "edits": cand_edits,
        })
    return items
