# 实验目的：从冻结五路生成可重放的本地核对包，并仅导出去标识的分支分析表。
# Snapshots | policies | utterances per run | local-only utterance records
#         4 |        2 |                 24 | 192
"""No raw sentences, IDs, or response bodies go into the versioned summaries."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from audit_live24_eval import LIVE, table
from audit_live24_replay_paths import rescore, verify

GROUPS = ("first", "second", "distinct1", "distinct2", "third", "distinct3", "fourth", "distinct4")


def read_csv(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def results(d):
    rows = json.loads((d / "five.json").read_text())
    for name, label, weight in (("original", "original", 0.63), ("common", "shared", 2.5)):
        verify(d, rescore(rows, name, weight), label)
    return read_csv(d / "positions.csv")


def summary():
    dest = LIVE / "publication"
    dest.mkdir(exist_ok=True)
    initial = {g: results(LIVE / ("locked-" + g)) for g in GROUPS}
    all_rows = {g: results(LIVE / ("production-" + g)) for g in GROUPS}
    gate_rows = {g: read_csv(LIVE / ("production-" + g) / "gate-positions.csv") for g in GROUPS}
    rows, preview = [], []
    labels = {"READ": "READ 代价偏高", "LM": "LM 代价偏高", "both": "两项均偏高", "correct": "原分数已选对"}
    info = read_csv(LIVE / "production-first" / "public-gaps.csv")
    for j, gap in enumerate(info):
        first = all_rows["first"][j]
        n = int(first["number"])
        assert all(r[j]["target"] == first["target"] and int(r[j]["number"]) == n for r in all_rows.values())
        row = dict(number=n, term=first["target"], four=gap["four_cover"], original_4=first["four_hit"])
        row.update(default_wrong_branch=gap["side"])
        for name in GROUPS:
            r = all_rows[name][j]
            assert gate_rows[name][j]["term"] == r["target"]
            row[name + "_before"] = initial[name][j]["coverage"]
            row[name + "_gated_hit"] = gate_rows[name][j]["hit"]
            row.update(
                {name + "_" + k: r[k] for k in ("flash_hit", "coverage", "original_hit", "shared_hit")}
            )
        rows.append(row)
        local = dict(
            句序=n,
            目标词=first["target"],
            四路覆盖=gap["four_cover"],
            四路复选=first["four"],
            五路原分数=first["original"],
            原分数归因=labels[gap["side"]],
            READ差=gap["read"],
            加权LM差=gap["lm"],
            总差=gap["delta"],
        )
        for k, name in zip(
            GROUPS,
            ["首轮", "第二轮", "首轮严格", "第二轮严格", "第三轮", "第三轮严格", "第四轮", "第四轮严格"],
            strict=True,
        ):
            local[name + "补查前第五路"] = initial[k][j]["flash"]
            local[name + "第五路"] = all_rows[k][j]["flash"]
            local[name + "五路覆盖"] = all_rows[k][j]["coverage"]
            local[name + "复选"] = all_rows[k][j]["shared"]
            local[name + "原门限复选"] = gate_rows[k][j]["form"]
        preview.append(local)
    assert len(rows) == 25 and all(len(v) == 25 for v in gate_rows.values())
    table(dest / "positions.csv", rows)
    table(LIVE / "table2_flash_live24_positions.csv", preview)
    print(
        "positions",
        len(rows),
        "aggregate counts",
        [(g, sum(int(r["shared_hit"]) for r in v)) for g, v in all_rows.items()],
    )
    for src, key in [
        ("network.csv", "network"),
        ("main1/streams.csv", "streams"),
        ("production-first/public-gaps.csv", "gaps"),
        ("confirm/scores.csv", "before-scores"),
        ("confirm/coverage.csv", "before-coverage"),
        ("dualsweep.csv", "priors"),
        ("enhanced-overview/scores.csv", "scores"),
        ("enhanced-overview/grid.csv", "grid"),
        ("enhanced-overview/holdout.csv", "holdout"),
        ("enhanced-overview/coverage.csv", "coverage"),
        ("factors.csv", "factors"),
        ("read-gaps.csv", "read-gaps"),
        ("gates.csv", "gates"),
        ("supplement.csv", "supplement"),
    ]:
        target = dest / (key + ".csv")
        target.write_bytes((LIVE / src).read_bytes())
        for line in read_csv(target):
            assert not set(line).intersection({"id", "snippet", "reference", "offered", "utterance", "url"})
    return dest


def package(dest):
    files = {}
    for k in GROUPS:
        for name, folder in (("before/", "locked-"), ("", "production-")):
            d = LIVE / (folder + k)
            for f in d.glob("*"):
                assert f.suffix in {".json", ".csv"}
                files[name + k + "/" + f.name] = f
    for file in (
        "network.csv",
        "units.json",
        "acopts.csv",
        "dualsweep.csv",
        "table2_flash_live24_positions.csv",
    ):
        files[file] = LIVE / file
    for dirname in ("overview", "overview-last", "confirm", "enhanced-overview", dest.name):
        for f in (LIVE / dirname).glob("*.csv"):
            files[dirname + "/" + f.name] = f
    for n in range(1, 5):
        raw = ("", "live2", "live3", "fresh4")[n - 1]
        for name in (raw, "filtered" + str(n), "enhanced" + str(n), "enhancedStrict" + str(n)):
            files["sources/" + (name or "live1") + ".csv"] = LIVE / name / "source-list.csv"
            if (LIVE / name / "attempts.json").is_file():
                files["sources/" + name + ".json"] = LIVE / name / "attempts.json"
    files["audit_live24_replay_paths.py"] = Path(__file__).with_name("audit_live24_replay_paths.py")
    files["README.md"] = LIVE / "package-notes.md"
    archive = LIVE / "table2_flash_live24.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for name, f in sorted(files.items()):
            z.writestr(name, f.read_bytes())
        z.writestr(
            "SHA256SUMS",
            "".join(
                f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {name}\n" for name, f in sorted(files.items())
            ),
        )
    print("package", len(files) + 1, hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    package(summary())
