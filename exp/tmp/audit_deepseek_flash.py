# Compare DeepSeek Flash FIM with four frozen Qwen runs on the same 267 continuations.
# Target-answer hits       0.5B       1.7B        3B        7B       Flash
# All                    26/267     20/267    20/267    29/267     145/267
# Tuned 13                13/13       3/13      3/13      5/13       10/13
# Other 254              13/254     17/254    17/254    24/254     135/254
# Book passages           0/110      0/110     0/110     0/110      64/110
# Reviewed               25/256     18/256    20/256    28/256     141/256
"""Verify the five-model report offline. Only --collect uses the paid DeepSeek endpoint."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from getpass import getpass
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time

from audit_qwen_history_report import (
    BANK, EXP, METRICS, MODELS, REVIEW_NOTE, RUFINA_UID, check, grade, safe, sha,
    validate_predictions, verify_bank,
)

QUESTIONS = BANK / "questions.json"
PUBLISHED = BANK / "deepseek_flash.json"
QUESTIONS_SHA256 = "31d565993fa05e36d0cf23e3debcd73c6c4604e8b5c7a8b015c4df06657f5fb9"
HOST = "api.deepseek.com"
ROUTE = "/beta/completions"
MODEL = "deepseek-flash"
GENERATION = dict(model=MODEL, temperature=0, max_tokens=8, stream=False)


def questions():
    raw = QUESTIONS.read_bytes()
    if sha(raw) != QUESTIONS_SHA256:
        raise ValueError("Unexpected prompt bank")
    items = json.loads(raw)["items"]
    if len(items) != 267 or len({q["uid"] for q in items}) != len(items):
        raise ValueError("Missing or duplicate prompt")
    return {q["uid"]: q["prompt"] for q in items}


def complete(uid, prompt, token, context):
    body = json.dumps(dict(GENERATION, prompt=prompt), ensure_ascii=False).encode("utf8")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + token}
    # Fixed HTTPS origin, no redirects. Only retry a request explicitly rate limited.
    for wait in (1, 3, 8, None):
        conn = HTTPSConnection(HOST, timeout=90, context=context)
        try:
            conn.request("POST", ROUTE, body=body, headers=headers)
            response = conn.getresponse()
            payload = response.read()
            status = response.status
        finally:
            conn.close()
        if status == 200:
            break
        if status != 429 or wait is None:
            raise RuntimeError(f"HTTP {status}")
        time.sleep(wait)
    data = json.loads(payload)
    if len(data["choices"]) != 1:
        raise ValueError("Expected exactly one completion")
    choice = data["choices"][0]
    text = choice["text"]
    if not isinstance(text, str) or "\x00" in text:
        raise ValueError("Invalid completion")
    row = {
        "uid": uid, "model": data["model"], "created": data.get("created"),
        "system_fingerprint": data.get("system_fingerprint"),
        "text": text, "finish_reason": choice.get("finish_reason"),
        "usage": {k: data["usage"][k] for k in (
            "prompt_tokens", "completion_tokens", "total_tokens",
            "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"
        ) if k in data["usage"]},
    }
    if token in json.dumps(row) or re.search(r"sk-[A-Za-z0-9]{20,}", json.dumps(row)):
        raise ValueError("Unexpected private text in response")
    return row


def failure(exc):
    return str(exc) if re.fullmatch(r"HTTP [0-9]{3}", str(exc)) else type(exc).__name__


def collect(output, workers):
    inputs = questions()
    seen = set()
    if output.exists():
        for line in output.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            if (r["uid"] not in inputs or r["uid"] in seen or r["model"] != MODEL
                    or not isinstance(r["text"], str)):
                raise ValueError("Unexpected or repeated result in output")
            seen.add(r["uid"])
    pending = [uid for uid in inputs if uid not in seen]
    print("Already complete", len(seen), "pending", len(pending), flush=True)
    if not pending:
        return 0
    token = os.environ.get("DEEPSEEK_API_KEY")
    if not token:
        if not sys.stdin.isatty():
            raise SystemExit("Provide DEEPSEEK_API_KEY or run from an interactive terminal")
        token = getpass("DeepSeek API key (hidden): ")
    if not token or any(x.isspace() for x in token):
        raise SystemExit("Invalid API key format")
    context = ssl.create_default_context()
    failures = []
    with output.open("a", encoding="utf8") as out:
        def save(row):
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            out.flush()
            seen.add(row["uid"])
            if len(seen) % 25 == 0 or len(seen) == len(inputs):
                print("Saved", len(seen), "/", len(inputs), flush=True)

        first = pending.pop(0)
        try:
            first_row = complete(first, inputs[first], token, context)
        except Exception as exc:
            print("First request failed", failure(exc))
            return 1
        save(first_row)
        print("First saved", first_row["model"], first_row["usage"], flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(complete, key, inputs[key], token, context): key for key in pending}
            for task in as_completed(tasks):
                try:
                    row = task.result()
                except Exception as exc:
                    failures.append(tasks[task])
                    print("No completion", tasks[task], failure(exc), flush=True)
                    continue
                save(row)
    if failures or len(seen) != len(inputs):
        print("Incomplete", len(failures), flush=True)
        return 1
    return 0


def index_rows(records):
    indexed = {}
    for row in records:
        uid = row["uid"]
        check(uid not in indexed, f"Duplicate Flash continuation {uid}")
        check(row["model"] == MODEL, f"Unexpected model for {uid}")
        check(isinstance(row["text"], str), f"Missing output for {uid}")
        check(row["finish_reason"] in {"length", "stop"}, f"Incomplete result for {uid}")
        use = row["usage"]
        check(0 <= use["completion_tokens"] <= GENERATION["max_tokens"], f"Bad length for {uid}")
        check(use["prompt_tokens"] + use["completion_tokens"] == use["total_tokens"],
              f"Bad usage for {uid}")
        indexed[uid] = row
    check(indexed.keys() == questions().keys(), "Expected one record per frozen UID")
    return indexed


def compare(rows):
    items, gold = verify_bank(BANK, EXP / "qwen2_open_recall_questions.json")
    qwen_raw = (BANK / "results.json").read_bytes()
    qwen = json.loads(qwen_raw)
    check(qwen["questions_sha256"] == QUESTIONS_SHA256, "Different Qwen input bank")
    check(qwen["models"] == MODELS, "Different Qwen models")
    other = qwen["predictions"]
    validate_predictions(other, items, gold)
    flash = {}
    usage = Counter()
    for q in items:
        uid = q["uid"]
        row = rows[uid]
        usage.update(row["usage"])
        scores = grade(row["text"].strip(), gold[q["id"]]["aliases"])
        flash[uid] = {"response": row, **scores}
    groups = {
        "all": items,
        "tuned13": [q for q in items if q.get("selection") == "tuned13"],
        "other254": [q for q in items if q.get("selection") != "tuned13"],
        "other_hits": [q for q in items if q.get("selection") == "hit05"],
        "no_prior_hit": [q for q in items if "selection" not in q],
        "reviewed": [q for q in items if "flag" not in q and q["uid"] != RUFINA_UID],
        "qwen_missed": [q for q in items if not any(
            r["answer"] for r in other[q["uid"]].values()
        )],
    }
    passage_targets = {q["id"] for q in items if q["kind"] == "passage"}
    groups["non_passage"] = [q for q in items if q["kind"] != "passage"]
    groups["same_targets_non_book"] = [
        q for q in groups["non_passage"] if q["id"] in passage_targets
    ]
    for group in ("common", "rare"):
        groups[group] = [q for q in items if gold[q["id"]]["group"] == group]
    for kind in sorted({q["kind"] for q in items}):
        groups[kind] = [q for q in items if q["kind"] == kind]
    for target in gold:
        subset = [q for q in items if q["id"] == target]
        groups[target] = subset
        passages = [q for q in subset if q["kind"] == "passage"]
        if passages:
            groups[f"{target}/passage"] = passages

    metrics = {}
    for name, subset in groups.items():
        uids = [q["uid"] for q in subset]
        hits = {model: sum(other[u][k]["answer"] for u in uids) for k, model in MODELS.items()}
        scores = {key: sum(flash[u][key] for u in uids) for key in METRICS}
        metrics[name] = {"n": len(uids), "qwen_answers": hits, "flash": scores}
        print(f"{name:<24} {len(uids):3}", *(f"{n:4}" for n in hits.values()),
              f"{scores['answer']:5}   {scores['answer']/len(uids):.2%}")
    paired = Counter((other[u]["7"]["answer"], result["answer"]) for u, result in flash.items())
    report = {
        "questions_sha256": QUESTIONS_SHA256, "qwen_results_sha256": sha(qwen_raw),
        "endpoint": f"https://{HOST}{ROUTE}", "parameters": GENERATION,
        "usage": dict(usage), "metrics": metrics,
        "paired_with_qwen25_7b": {
            "both": paired[True, True], "flash_only": paired[False, True],
            "qwen_only": paired[True, False], "neither": paired[False, False],
        },
        "predictions": flash,
    }
    return report, items, gold, other


def write_csv(path, items, gold, other, flash):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        header = ["目标词", "中文线索", "模型实际输入", MODEL, "Flash 答案命中", "Flash 全文提及"]
        for model in MODELS.values():
            header += [model, model + " 答案命中"]
        writer.writerow(header + ["目标词及别名", "类别", "选题", "题干备注", "UID"])
        for q in items:
            uid = q["uid"]
            t, result = gold[q["id"]], flash[uid]
            row = [t["canonical"], q["summary"], safe(q["prompt"]),
                   safe(result["response"]["text"]), int(result["answer"]), int(result["mention"])]
            for label in MODELS:
                pred = other[uid][label]
                row += [safe(pred["generated"]), int(pred["answer"])]
            note = REVIEW_NOTE if uid == RUFINA_UID else q.get("note", "")
            writer.writerow(row + [" / ".join(t["aliases"]), q["kind"],
                                   q.get("selection", "no_prior_hit"), note, uid])


def write_target_csv(path, gold, metrics):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        header = ["目标词", "题数"]
        for model in (*MODELS.values(), MODEL):
            header.extend([model + " 命中数", model + " 命中率"])
        writer.writerow(header + ["原文题数", "Flash 原文命中", "其他题数", "Flash 其他命中"])
        for key, item in gold.items():
            m = metrics[key]
            n, hits = m["n"], m["flash"]["answer"]
            row = [item["canonical"], n]
            for score in (*m["qwen_answers"].values(), hits):
                row.extend([score, f"{score/n:.2%}"])
            passage = metrics.get(f"{key}/passage")
            size = passage["n"] if passage else 0
            correct = passage["flash"]["answer"] if passage else 0
            writer.writerow(row + [size, correct, n - size, hits - correct])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--collect", type=Path, help="Paid API run. Append responses to this JSONL")
    source.add_argument("--from-run", type=Path, help="Score this completed JSONL offline")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--export", type=Path, help="Write a new scored JSON with --from-run")
    parser.add_argument("--csv", type=Path, help="Create a five-model spreadsheet preview")
    parser.add_argument("--target-csv", type=Path, help="Create a per-target summary CSV")
    args = parser.parse_args()
    if args.collect:
        if args.export or args.csv or args.target_csv:
            parser.error("Finish --collect first, then use --from-run to export")
        return collect(args.collect, args.workers)
    if args.from_run:
        with args.from_run.open(encoding="utf8") as stream:
            rows = index_rows(map(json.loads, stream))
    else:
        if args.export:
            parser.error("--export requires --from-run")
        existing = json.loads(PUBLISHED.read_bytes())
        rows = index_rows(p["response"] for p in existing["predictions"].values())
    print(f"{'Group':<24}   N  0.5B 1.7B   3B   7B Flash   Flash %")
    report, items, gold, other = compare(rows)
    if not args.from_run:
        check(report == existing, "Saved scores or request metadata do not match")
    if args.export:
        with args.export.open("x", encoding="utf8") as out:
            json.dump(report, out, ensure_ascii=False, indent=2)
            out.write("\n")
    if args.csv:
        write_csv(args.csv, items, gold, other, report["predictions"])
    if args.target_csv:
        write_target_csv(args.target_csv, gold, report["metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
