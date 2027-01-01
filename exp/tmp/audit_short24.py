# 实验目的：固定 24 句四路转写，比较新旧单句提示在两种后编辑模型上的效果。
# Per model   | Control | Short prompts | Total outputs | cn18 fallbacks
# DeepSeek    |      24 |      29 x 24  |           720 |              0
# Llama       |      24 |      29 x 24  |           720 |              3
"""One generation per (backend, global prompt, utterance). No reference or target data."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import resource
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_fifth_generate as gen

ROOT = gen.RUN
FROZEN = ROOT.parent / "deepseek24plain/control/queries.jsonl"
SHA = "f3ef484f6f383bb4d99386cd628a0edf6160d778b6aa1c08efbd5392b018a6c5"
SIZES = {"LS-clean": 12, "LS-other": 10, "SPGI-val": 2}
MODELS = ("llama", "deepseek")
PROMPTS = json.loads((HERE.parent / "table2_fifth/short24.json").read_text(encoding="utf-8"))
FILE = "hyp/selected.0-of-1.jsonl"
if gen.FORMAT == "D":
    from audit_context24 import WINDOWS, load_history

    PROMPTS = {k: PROMPTS["cn18"] for k in WINDOWS}


def cohort():
    source = FROZEN.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA or gen.FORMAT not in {"C", "D"}:
        raise ValueError("Unexpected ASR projection or format")
    items = [json.loads(buf) for buf in source.splitlines()]
    assert Counter(r["ds"] for r in items) == SIZES
    assert len({r["q"]["id"] for r in items}) == 24
    assert all(set(r["q"]) == {"id", "history", "current"} and not r["q"]["history"] for r in items)
    return items


def queries_for(items, key):
    if gen.FORMAT != "D":
        return [r["q"] for r in items]
    prior = load_history(ROOT, items, key)
    return [dict(r["q"], history=prior[r["q"]["id"]][1]) for r in items]


def reuse(model, key, queries, dest, done):
    """Only reuse the same backend, utterance and exact messages, including the history."""
    earlier = [ROOT.parent / "tune24" / f"{model}-cn18" / FILE]
    earlier.extend(ROOT / f"{model}-{k}" / FILE for k in WINDOWS if k != key)
    needed = {(q["id"], gen.hash_prompt(q)) for q in queries if q["id"] not in done}
    with dest.open("a", encoding="utf-8") as out:
        for path in earlier:
            if not needed or not path.is_file():
                continue
            with path.open() as stream:
                for row in map(json.loads, stream):
                    pair = row["id"], row["hash"]
                    if pair in needed:
                        assert (model == "deepseek") == ("provider_model" in row)
                        out.write(gen.line(row) + "\n")
                        needed.remove(pair)
    after = checked(dest, queries)
    print("reused", model, key, len(after) - len(done), flush=True)
    return after


def configure(model, key):
    prompt = PROMPTS[key]
    if (
        key == "original"
        and hashlib.sha256(prompt.encode()).hexdigest()
        != "db20cafc0d814b7d4946cce8df02046afe8e584b240d62a69c7e6d2f2e45c5f2"
    ):
        raise ValueError("Unexpected historical control")
    if key != "original" and not 0 < len(prompt) <= 40:
        raise ValueError("Prompt too long")
    if model not in MODELS or not key.isalnum() or "\n" in prompt or prompt.strip() != prompt:
        raise ValueError("Invalid trial")
    # Both backends use the same system message. Separate outputs for each trial.
    gen.SYSTEM_B = prompt
    gen.RUN = ROOT / f"{model}-{key}"
    return gen.RUN


def checked(path, queries):
    expected = {q["id"]: gen.hash_prompt(q) for q in queries}
    rows = {}
    if path.is_file():
        with path.open("rb") as src:
            for buf in src:
                row = json.loads(buf)
                uid = row["id"]
                assert buf.endswith(b"\n") and uid not in rows and row["hash"] == expected[uid]
                assert row["finish"] in ("length", "stop") and 0 <= row["output_tokens"] <= 384
                rows[uid] = (row, hashlib.sha256(buf).hexdigest())
    return rows


def api(dest, queries, done):
    sys.path.insert(0, str(HERE.parents[1]))
    from model.backends.llm_postedit import DeepSeekPostEditor

    def request(q):
        editor = DeepSeekPostEditor(
            system_prompt=gen.SYSTEM_B, thinking="disabled", web="off", history=q["history"]
        )
        hyp = q["current"]
        payload = editor.request(hyp)
        assert payload["messages"] == gen.messages(q) and "tools" not in payload
        result = editor.generate(hyp)
        assert (
            result["requests"] == 1 and result["searches"] == 0 and result["finish"] in ("stop", "length")
        )
        return dict(id=q["id"], hash=gen.hash_prompt(q), **result)

    with dest.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(request, q) for q in queries if q["id"] not in done]
        saved = len(done)
        for job in as_completed(jobs):
            try:
                row = job.result()
            except Exception as exc:
                print("failed", dest.parent.parent.name, type(exc).__name__, flush=True)
                continue
            out.write(gen.line(row) + "\n")
            out.flush()
            os.fsync(out.fileno())
            saved += 1
            if saved % 6 == 0:
                print("saved", dest.parent.parent.name, saved, flush=True)


def export(keys):
    """Check the production parser against the exact scored candidates, without a request."""
    sys.path.insert(0, str(HERE.parents[1]))
    from eval.postedit import load_candidates
    from exp.postedit import candidate
    from model.backends.llm_postedit import DeepSeekPostEditor

    items = cohort()
    for key in keys:
        run = configure("deepseek", key)
        queries = queries_for(items, key)
        raw = checked(run / FILE, queries)
        dest = run / "candidates"
        dest.mkdir(exist_ok=True)
        for ds, n in SIZES.items():
            path = run / "score" / (ds + ".jsonl")
            scores = {s["id"]: s for s in map(json.loads, path.read_text().splitlines())}
            output = []
            for r, q in zip(items, queries, strict=True):
                if r["ds"] != ds:
                    continue
                editor = DeepSeekPostEditor(system_prompt=PROMPTS[key], history=q["history"])
                uid = q["id"]
                row, digest = raw[uid]
                assert scores[uid]["row_hash"] == digest
                assert editor.request(q["current"])["messages"] == gen.messages(q)
                c = candidate(editor, ds, uid, q["current"], "en", row)
                assert c["texts"] == [scores[uid]["edited"]] and c["reason"] == scores[uid]["reason"]
                output.append(c)
            assert len(scores) == len(output) == n
            file = dest / path.name
            payload = "".join(gen.line(c) + "\n" for c in output)
            if file.exists():
                assert file.read_text() == payload
            else:
                file.write_text(payload)
            assert load_candidates(dest, ds, [scores] * 4).keys() == scores.keys()
        print("exported", run.name, len(raw))


def main():
    os.umask(0o077)
    if not __debug__:
        sys.exit("Python assertions required")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.pop("SSLKEYLOGFILE", None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*MODELS, "export"))
    parser.add_argument("keys", nargs="+", choices=PROMPTS)
    parser.add_argument(
        "--fresh-llama",
        action="store_true",
        help="Run a separate post-selection Llama confirmation without importing other trials",
    )
    args = parser.parse_args()
    if args.fresh_llama and (args.model != "llama" or gen.FORMAT != "D"):
        parser.error("--fresh-llama is for Llama context confirmation only")
    if args.model == "export":
        return export(args.keys)
    items = cohort()
    if len(set(args.keys)) != len(args.keys) or (
        gen.FORMAT == "C" and len(set(PROMPTS.values())) != len(PROMPTS)
    ):
        raise ValueError("Duplicate prompt")
    failures = []
    for key in args.keys:
        queries = queries_for(items, key)
        run = configure(args.model, key)
        dest = run / FILE
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (run / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            done = checked(dest, queries)
            if gen.FORMAT == "D" and not args.fresh_llama:
                done = reuse(args.model, key, queries, dest, done)
            if len(done) < len(queries):
                if args.model == "llama":
                    prompts = run / "prompt/selected.jsonl"
                    prompts.parent.mkdir(exist_ok=True)
                    prompts.write_text("".join(gen.line(q) + "\n" for q in queries), encoding="utf-8")
                    gen.run(argparse.Namespace(datasets=["selected"], rank=0, parts=1))
                else:
                    api(dest, queries, done)
            rows = checked(dest, queries)
            if len(rows) != len(queries):
                failures.append(key)
            else:
                print("complete", run.name, len(rows), flush=True)
    if failures:
        raise SystemExit(f"Incomplete runs: {failures}")


if __name__ == "__main__":
    main()
