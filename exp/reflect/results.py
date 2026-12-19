"""Read and resume sharded JSONL experiment results."""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path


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
