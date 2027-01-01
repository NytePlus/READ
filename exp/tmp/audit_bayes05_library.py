# 实验目的：用固定公开出版站点读取同章更早检索出的书目，只有书号会进入 HTTP 请求。
# Distinct lookups | downloaded full texts stored | labels sent
#              16 |                            0 | 0
"""Public client for the disconnected cluster. No IDs, utterances, labels or model keys."""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from model.backends.public_library import plain_chapter

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("queries", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    os.umask(0o077)
    with a.out.open("x") as out:
        for i, row in enumerate(json.loads(a.queries.read_bytes()), 1):
            assert set(row) == {"url", "stems"}
            samples = plain_chapter(row["url"], row["stems"])
            record = dict(**row, fragments=samples, at=datetime.now(timezone.utc).isoformat())
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(i, row["url"].split("/")[-3], len(samples), flush=True)
            time.sleep(1)
