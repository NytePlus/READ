# 实验目的：仅向思必驰发送冻结的 24 条 REFLECT 转写，复用提示 C，保存每句的一次纠错结果。
# 范围           | LS-clean | LS-other | SPGI | 合计
# 输入句数       | 12       | 10       | 2    | 24
# 参考词项出现数 | 12       | 11       | 2    | 25
"""Run prepare without credentials. Run send only with the named variable in the process environment."""

import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import os
import resource
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from audit_fifth_generate import FORMAT, RUN, SYSTEM_B, hash_prompt, line, messages


# Historical prompt C used SYSTEM_B without history. Keep its input and cache hashes stable.
CONFIGS = {"deepseek24": "default", "deepseek24plain": "disabled"}
SIZES = {"LS-clean": 12, "LS-other": 10, "SPGI-val": 2}
MANIFEST = Path(__file__).resolve().parents[1] / "table2_fifth/all-targets.csv"
MANIFEST_SHA = "3fa0efb12983e8e123217823bce7be0d75c06bd5852af90a205563f2b09b822c"
PROJECTION = RUN / "control/queries.jsonl"
EXPECTED = "f3ef484f6f383bb4d99386cd628a0edf6160d778b6aa1c08efbd5392b018a6c5"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cohort():
    assert digest(MANIFEST) == MANIFEST_SHA
    with MANIFEST.open(encoding="utf-8-sig") as f:
        fields = [r for r in csv.DictReader(f) if r["prompt"] == "C"]
    assert len(fields) == 25 and len({t["target"] for t in fields}) == 13
    assert {t["dataset"] for t in fields} == SIZES.keys()
    ids = {ds: {t["id"] for t in fields if t["dataset"] == ds} for ds in SIZES}
    assert {ds: len(u) for ds, u in ids.items()} == SIZES
    return ids


def prepare():
    assert FORMAT == "C" and (RUN.name in CONFIGS or RUN.name == "llama24")
    for d in ("control", "logs", "hyp", "score", "report"):
        (RUN / d).mkdir(mode=0o700, exist_ok=True, parents=True)
    for d in ("prompt", "base"):
        src = RUN.parent / d
        assert src.is_dir()
        dst = RUN / d
        if not dst.exists():
            dst.symlink_to(src, target_is_directory=True)
        assert dst.samefile(src)
    todo, local = [], {}
    for ds, ids in cohort().items():
        path = RUN / "prompt" / (ds + ".jsonl")
        meta = json.loads((RUN / "base" / (ds + ".meta.json")).read_bytes())
        assert digest(path) == meta["prompts_sha"]
        parts = 2 if ds == "SPGI-val" else 1
        matches = {}
        for f in (RUN.parent / "runC/hyp").glob(ds + ".*-of-*.jsonl"):
            with f.open() as fh:
                for row in map(json.loads, fh):
                    uid = row["id"]
                    if uid in ids:
                        assert uid not in matches
                        matches[uid] = (row["hash"], f.name)
                        if RUN.name == "llama24":
                            local.setdefault(f.name, []).append(row)
        assert matches.keys() == ids
        with path.open() as fh:
            for i, q in enumerate(map(json.loads, fh)):
                uid = q["id"]
                if uid not in ids:
                    continue
                q["history"] = ""
                assert messages(q)[1] == {"role": "user", "content": q["current"]}
                bucket = f"{ds}.{i % parts}-of-{parts}.jsonl"
                assert matches.pop(uid) == (hash_prompt(q), bucket)
                todo.append(dict(ds=ds, file=bucket, hash=hash_prompt(q), q=q))
        assert not matches
        print(ds, len(ids), "identical inputs")
    assert len(todo) == 24
    data = "".join(line(q) + "\n" for q in todo)
    if PROJECTION.exists():
        assert PROJECTION.read_text() == data
    else:
        with PROJECTION.open("x") as f:
            f.write(data)
    assert digest(PROJECTION) == EXPECTED
    if RUN.name == "llama24":
        # Same-card control. Reuse the original Llama outputs without regeneration.
        for name, rows in local.items():
            dest = RUN / "hyp" / name
            content = "".join(line(row) + "\n" for row in rows)
            if dest.exists():
                assert dest.read_text() == content
            else:
                dest.write_text(content)
    print("frozen", len(todo), digest(PROJECTION))


def generate(q, editor):
    hyp = q["current"]
    assert editor.request(hyp)["messages"] == messages(q)
    result = editor.generate(hyp)
    assert result["finish"] in ("stop", "length") and not result["searches"]
    return dict(
        id=q["id"],
        hash=hash_prompt(q),
        **result,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )


def send(expected):
    assert FORMAT == "C" and RUN.name in CONFIGS and expected == digest(PROJECTION) == EXPECTED
    queries = [json.loads(r) for r in PROJECTION.read_text().splitlines()]
    assert len(queries) == len({r["hash"] for r in queries}) == sum(SIZES.values())
    from model.backends.llm_postedit import DeepSeekPostEditor

    editor = DeepSeekPostEditor(thinking=CONFIGS[RUN.name], system_prompt=SYSTEM_B)
    lock = (RUN / "control/send.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    paths = sorted({e["file"] for e in queries})
    done = {}
    for name in paths:
        assert Path(name).name == name and name.endswith(".jsonl")
        p = RUN / "hyp" / name
        if p.exists():
            with p.open() as f:
                for row in map(json.loads, f):
                    assert row["hash"] not in done
                    done[row["hash"]] = row["id"]
    for j, r in enumerate(queries, 1):
        q = r["q"]
        assert not q["history"] and hash_prompt(q) == r["hash"]
        if r["hash"] in done:
            assert done[r["hash"]] == q["id"]
            continue
        row = generate(q, editor)
        with (RUN / "hyp" / r["file"]).open("a") as f:
            f.write(line(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        done[row["hash"]] = row["id"]
        print("saved", j, r["ds"], row["finish"], row["output_tokens"], flush=True)
    assert len(done) == len(queries)
    print("complete", len(done))


def export():
    """Replay the exact API replies through the regular candidate builder. Never contacts the API."""
    from exp.postedit import candidate
    from model.backends.llm_postedit import DeepSeekPostEditor

    assert FORMAT == "C" and RUN.name in CONFIGS and digest(PROJECTION) == EXPECTED
    editor = DeepSeekPostEditor(thinking=CONFIGS[RUN.name], system_prompt=SYSTEM_B)
    dest = RUN / "candidates"
    dest.mkdir(exist_ok=True)
    inputs = [json.loads(row) for row in PROJECTION.read_text().splitlines()]
    for ds, n in SIZES.items():
        saved = {}
        for file in (RUN / "hyp").glob(ds + ".*.jsonl"):
            with file.open() as stream:
                for raw in map(json.loads, stream):
                    assert raw["id"] not in saved
                    saved[raw["id"]] = raw
        assert len(saved) == n
        output = []
        for item in inputs:
            if item["ds"] != ds:
                continue
            q = item["q"]
            raw = saved.pop(q["id"])
            assert raw["hash"] == item["hash"] == hash_prompt(q)
            assert editor.request(q["current"])["messages"] == messages(q)
            for field, value in dict(requests=1, searches=0, failed_searches=0, results=0).items():
                assert raw.get(field, value) == value
                raw.setdefault(field, value)
            output.append(candidate(editor, ds, q["id"], q["current"], "en", raw))
        assert not saved and len(output) == n
        path = dest / (ds + ".jsonl")
        data = "".join(line(row) + "\n" for row in output)
        if path.exists():
            assert path.read_text() == data
        else:
            path.write_text(data)
        print("candidates", ds, len(output), sum(row["reason"] == "edit" for row in output))


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    if not __debug__:
        sys.exit("Python assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "send", "export"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "export":
        export()
    else:
        try:
            send(args.sha256)
        except Exception as err:
            sys.exit("Stopped: " + type(err).__name__)
