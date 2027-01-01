# 实验目的：仅用训练集建本地检索库，所有 LM 版本共用同一份无参考上下文，网页查询不接触训练文本。
# LS train splits | ASRU bilingual training set | evaluation rows indexed
#               3 |                     200 h | 0
"""Load only official training transcripts. Offline, including code-switched inputs."""

import os
import re
import sys
import zipfile
from pathlib import Path

from audit_full05_draft import ROOT, SIZES, get, line

from model.backends.term_corpus import TermCorpus, build

DATA = Path(os.environ["R"]) / "data"


def ls():
    for name in ("train-clean-100", "train-clean-360", "train-other-500"):
        files = sorted((DATA / "LibriSpeech" / name).glob("*/*/*.trans.txt"))
        if not files:
            raise FileNotFoundError(name)
        print(name, len(files))
        for f in files:
            for text in f.read_text().splitlines():
                yield text.split(" ", 1)[1].lower()


def mixed():
    path = DATA / "ASRU2019_CodeSwitching" / "mix_200h_CN_EN.zip"
    with path.open("rb", buffering=2**20) as file, zipfile.ZipFile(file) as z:
        count = 0
        for member in sorted(z.infolist(), key=lambda m: m.header_offset):
            if not re.search(r"/data/category/G\d+/session\d+/[A-Za-z0-9_]+\.txt$", member.filename):
                continue
            raw = z.read(member).decode("utf-8-sig").strip()
            yield re.sub(r"\[[^]]{1,10}\]", "", raw).strip()
            count += 1
            if count % 25000 == 0:
                print("training texts", count)
        if count != 186479:
            raise ValueError("Unexpected training file count")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode not in ("mixed", "ls"):
        raise ValueError("Unknown index")
    dest = ROOT / "prior" / (mode + ".sqlite")
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        build(tmp, mixed() if mode == "mixed" else ls())
        tmp.replace(dest)
    index = TermCorpus(dest)
    for ds in SIZES:
        if (mode == "ls") != ds.startswith("LS-"):
            continue
        data, _ = get(ds)
        n = 0
        p = ROOT / "prior" / (ds + ".jsonl")
        with p.with_suffix(".tmp").open("w") as out:
            for i, (u, hyp) in enumerate(data.items(), 1):
                docs = index.search(hyp)
                n += bool(docs)
                out.write(line(dict(id=u, docs=docs)))
                if i % 2000 == 0:
                    print(ds, i, n)
        p.with_suffix(".tmp").replace(p)
        print("retrieved", ds, n, len(data))
