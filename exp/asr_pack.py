"""Pack unscored waveform files for sequential reads on shared storage."""

import argparse
from pathlib import Path
import hashlib
import json
import zipfile


def pack(out, model, rank, count, splits):
    dest = out / "packs"
    dest.mkdir(exist_ok=True)
    for ds in splits:
        src = out / f"{model}.{rank}.{ds}.jsonl"
        known = set()
        if src.exists():
            with src.open() as f:
                known = {json.loads(line)["key"] for line in f if line.endswith("\n")}
        archive = dest / f"{model}.{rank}.{ds}.zip"
        with zipfile.ZipFile(archive, "x") as z, (out / f"{ds}.jsonl").open() as f:
            for i, line in enumerate(f):
                if i % count != rank:
                    continue
                row = json.loads(line)
                key = hashlib.sha256(line.encode()).hexdigest()
                if len(row["texts"]) > 1 and key not in known:
                    z.write(row["audio"], key)
        print(archive, len(z.namelist()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("model")
    p.add_argument("rank", type=int)
    p.add_argument("count", type=int)
    p.add_argument("splits", nargs="+")
    pack(**vars(p.parse_args()))
