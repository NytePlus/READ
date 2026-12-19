"""Corpus metadata, manifest preparation and audio loading for READ experiments."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor

SAMPLE_RATE = 16000
DEV_DATASETS = ("LS-dev-clean", "LS-dev-other", "TEDLIUM3-dev")
TEST_DATASETS = (
    "LS-clean",
    "LS-other",
    "ASRU-test",
    "TALCS-test",
    "SWBD-test",
    "TEDLIUM3-test",
    "SPGI-val",
)
ALL_DATASETS = DEV_DATASETS + TEST_DATASETS

LIBRISPEECH_SPLITS = {"LS-clean": "test-clean", "LS-other": "test-other"}
CORPUS_SIZES = {"LS-clean": 2620, "LS-other": 2939, "TEDLIUM3-test": 1155, "SWBD-test": 1766, "SPGI-val": 39341, "ASRU-test": 16152, "TALCS-test": 15000}
DATASET_LANGUAGES = {
    **dict.fromkeys(DEV_DATASETS, "en"),
    "LS-clean": "en",
    "LS-other": "en",
    "TEDLIUM3-test": "en",
    "SWBD-test": "en",
    "SPGI-val": "en",
    "ASRU-test": "zh-en",
    "TALCS-test": "zh-en",
}


def _relative_audio(path: Path, data_root: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    return os.path.relpath(path, data_root)


def _librispeech_rows(split_path: Path, data_root: Path) -> Iterator[dict]:
    for transcript in sorted(split_path.rglob("*.trans.txt")):
        for line in transcript.read_text(encoding="utf-8").splitlines():
            utterance, text = line.split(maxsplit=1)
            audio = transcript.with_name(f"{utterance}.flac")
            yield {"id": utterance, "audio": _relative_audio(audio, data_root), "text": text}


def _tedlium_rows(split_path: Path, data_root: Path) -> Iterator[dict]:
    for transcript in sorted((split_path / "stm").glob("*.stm")):
        for line_number, raw_line in enumerate(transcript.read_text(encoding="utf-8").splitlines(), 1):
            line = raw_line.strip()
            if not line or line.startswith(";;"):
                continue
            recording, channel, _, start, end, _, text = line.split(maxsplit=6)
            if text == "ignore_time_segment_in_scoring":
                continue
            if channel != "1" or not 0 <= float(start) < float(end):
                raise ValueError(f"Invalid segment at {transcript}:{line_number}: {line}")
            audio = split_path / "sph" / f"{recording}.sph"
            yield {
                "id": f"{recording}-{line_number:05d}",
                "audio": _relative_audio(audio, data_root),
                "start": float(start),
                "end": float(end),
                "text": text,
            }


def prepare_corpora(data_root: Path, librispeech_root: Path, tedlium_root: Path) -> dict[str, int]:
    """Write JSONL manifests from the original transcripts and STM segments."""
    data_root.mkdir(parents=True, exist_ok=True)
    corpora = {
        name: _librispeech_rows(librispeech_root / split, data_root)
        for name, split in LIBRISPEECH_SPLITS.items()
    }
    corpora["TEDLIUM3-test"] = _tedlium_rows(tedlium_root / "legacy" / "test", data_root)

    counts = {}
    for name, rows in corpora.items():
        entries = list(rows)
        if len(entries) != CORPUS_SIZES[name]:
            raise ValueError(f"{name}: expected {CORPUS_SIZES[name]} utterances, found {len(entries)}")
        if len({row["id"] for row in entries}) != len(entries):
            raise ValueError(f"{name}: duplicate utterance IDs")

        destination = data_root / f"{name}.jsonl"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=data_root, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                for row in entries:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        counts[name] = len(entries)
    return counts


def _decode_audio(path: Path) -> Tensor:
    if path.suffix.lower() == ".wav":
        try:
            import soundfile
            from torchaudio.functional import resample

            values, rate = soundfile.read(path, dtype="float32", always_2d=True)
            if len(values) > 0:
                mono = torch.from_numpy(values.mean(axis=1))
                return mono if rate == SAMPLE_RATE else resample(mono, rate, SAMPLE_RATE)
        except Exception:
            pass
    if shutil.which("ffmpeg") is None:
        import soundfile
        from torchaudio.functional import resample

        values, rate = soundfile.read(path, dtype="float32", always_2d=True)
        if len(values) == 0:
            raise ValueError(f"No audio in {path}")
        return resample(torch.from_numpy(values.mean(axis=1)), rate, SAMPLE_RATE)
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode or not result.stdout:
        detail = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"Could not decode {path}: {detail}")
    return torch.frombuffer(bytearray(result.stdout), dtype=torch.float32)


def load_corpus(
    name: str,
    data_root: str | Path,
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    limit: int | None = None,
    exclude_ids: set[str] | None = None,
) -> Iterator[tuple[str, Tensor, int, str]]:
    """Yield (ID, mono waveform, sample rate, transcript) in manifest order."""
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    data_root = Path(data_root)
    last_path = None
    recording = None
    with (data_root / f"{name}.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index % num_shards != shard_index:
                continue
            if limit is not None and index // num_shards >= limit:
                break
            row = json.loads(line)
            if exclude_ids is not None and row["id"] in exclude_ids:
                continue
            path = data_root / row["audio"]
            if path != last_path:
                recording = _decode_audio(path)
                last_path = path
            audio = recording
            if "start" in row:
                start = round(row["start"] * SAMPLE_RATE)
                end = round(row["end"] * SAMPLE_RATE)
                if 0 < end - len(recording) <= 160:
                    end = len(recording)
                if not 0 <= start < end <= len(recording):
                    raise ValueError(f"{row['id']}: segment outside audio recording {path}")
                audio = recording[start:end].clone()
            yield row["id"], audio, SAMPLE_RATE, row["text"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=Path("data"), type=Path)
    parser.add_argument("--librispeech-root", type=Path)
    parser.add_argument("--tedlium-root", type=Path)
    args = parser.parse_args()
    counts = prepare_corpora(
        args.data_root,
        args.librispeech_root or args.data_root / "LibriSpeech",
        args.tedlium_root or args.data_root / "TEDLIUM_release-3",
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
