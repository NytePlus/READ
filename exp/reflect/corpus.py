"""Development manifests and audio iteration for REFLECT."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from data.corpora import SAMPLE_RATE, _decode_audio, _librispeech_rows, _tedlium_rows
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
