# Measure per-prompt recall for four base models and audit the fixed 39-output control.
# Model             Tuned     Reworded      Total
# Qwen2-0.5B        13/13       4/26        17/39
# Qwen3-1.7B-Base    3/13       5/26         8/39
# Qwen2.5-3B         3/13       6/26         9/39
# Qwen2.5-7B         5/13       7/26        12/39
"""Recompute scores from raw continuations. Uses the Python standard library only."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import re
import unicodedata

EXP = Path(__file__).resolve().parents[1]
BANK = EXP / "qwen_recall_history"
MODELS = {"05": "Qwen2-0.5B", "17": "Qwen3-1.7B-Base", "3": "Qwen2.5-3B", "7": "Qwen2.5-7B"}
COLUMNS = tuple(MODELS.values())


def normalize(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def load_split(root, split, label):
    rows = {}
    path = root / split / (label + ".jsonl")
    for v in read_jsonl(path):
        key = v["uid"]
        require(key not in rows, f"Duplicate prediction {key} in {path}")
        require(isinstance(v["generated"], str), f"Invalid output for {key}")
        require(isinstance(v["batch_size"], int) and v["batch_size"] > 0, f"Bad batch {key}")
        rows[key] = (v["generated"], v["batch_size"])
    return rows


@contextmanager
def write_gzip(path):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", mtime=0,
                                              fileobj=raw, compresslevel=6) as dest:
        yield dest
    tmp.replace(path)


def pack(bank, runs, output):
    # Each split is loaded independently. Dictionary removal rejects duplicate
    # questions and unexpected, missing or extra records in any model's results.
    splits = list(json.loads((bank / "inventory.json").read_text())["by_split"])
    for split in splits:
        if split == "archive_only":
            continue
        target = output / f"{split}.jsonl.gz"
        predictions = {label: load_split(runs, split, label) for label in MODELS}
        with write_gzip(target) as dst:
            for q in read_jsonl(bank / "questions.jsonl.gz"):
                if q["split"] != split:
                    continue
                key = q["uid"]
                require(q["eligible"], f"Ineligible UID {key} in run")
                values = {}
                for label, model in MODELS.items():
                    require(key in predictions[label], f"Missing {key} for {model}")
                    generated, size = predictions[label].pop(key)
                    values[model] = {"generated": generated, "batch_size": size}
                obj = {"uid": key, "outputs": values}
                dst.write((json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
            require(not any(predictions.values()), f"Unexpected rows in {split}")


def verify_coverage(bank, distinct, traces, traced_items):
    """Recount the identifiable historical inputs for each recorded search."""
    import csv

    index = json.loads((bank / "search_counts.json").read_text())
    with (bank / "search_coverage.tsv").open(encoding="utf8", newline="") as f:
        table = list(csv.DictReader(f, delimiter="\t"))
    require(len(index) == len(table) == len({row["search"] for row in table}),
            "Search index mismatch")
    by_step = defaultdict(list)
    for name, record in index.items():
        for step, total in record["round_counts"]:
            by_step[record["item"], step, total].append(name)
    printed = defaultdict(set)
    for key, step, total in traces:
        names = by_step[traced_items[key], step, total]
        if len(names) == 1:
            printed[names[0]].add(key)
    for row in table:
        tag = row["search"]
        meta = index[tag]
        counts = meta["round_counts"]
        seed = tag.replace("_quinson", "_seed_quinson") if tag in {
            "ledger_quinson", "formalcase_quinson"
        } else tag
        first = distinct[f"seed_batch/{seed}"]
        stored = distinct[f"exploration/{tag}.json"]
        total = counts[-1][1]
        require(meta["item"] == row["word"] and meta["method"] == row["method"],
                f"Search metadata mismatch for {tag}")
        require(counts[0] == [0, len(first)] and len(first) == int(row["first_batch"])
                and len(stored) == int(row["retained"]) and len(counts) == int(row["checkpoints"])
                and int(row["last_printed_count"]) == total, f"Search counts differ for {tag}")
        require(all(i < j and a < b for (i, a), (j, b) in zip(counts, counts[1:])),
                f"Invalid progress log for {tag}")
        require(len(printed[tag]) == int(row["printed"]), f"Logged input count differs for {tag}")
        known = first | stored | printed[tag] | distinct[f"partial/{tag}"]
        n = int(row["conservatively_accounted"])
        status = row["status"]
        require(status in {"reconstructed", "replayed", "single_batch", "partial"},
                f"Unknown status for {tag}")
        if status == "single_batch":
            require(len(first) == total == n and len(counts) == 1 and known <= first, f"Bad first batch {tag}")
        elif status == "partial":
            require(len(known) == n <= total, f"Unsupported count for {tag}")
        else:
            group = "recovered" if status == "reconstructed" else "replay"
            full = distinct[f"{group}/{tag}"]
            require(len(full) == total == n and known <= full,
                    f"Incomplete recovery of {tag}")


def verify_sources(bank):
    """Check ownership of each observation and the inventory before scoring any outputs."""
    inv = json.loads((bank / "inventory.json").read_text())
    owners = []
    recovery_path = bank / "recovery.json"
    recovery = json.loads(recovery_path.read_text()) if recovery_path.is_file() else {}
    audits = recovery.get("ranked_subset", {})
    record_order = {key: [] for tag in audits
                    for key in (f"recovered/{tag}", f"exploration/{tag}.json")}
    traces = []
    marks = defaultdict(int)
    counts = Counter()
    distinct = defaultdict(set)
    for obs in read_jsonl(bank / "observations.jsonl.gz"):
        key, source = obs["uid"], obs["source"]
        counts[source] += 1
        distinct[source].add(key)
        owners.append(key)
        if source == "trace/public-output":
            meta = obs.get("meta", {})
            traces.append((key, meta.get("step"), meta.get("seen")))
        if source in record_order:
            record_order[source].append(key)
        if "reported_correct" in obs:
            require(type(obs["reported_correct"]) is bool, f"Bad label for {key}")
            marks[key] |= 2 if obs["reported_correct"] else 1
        if "generated" in obs:
            require(isinstance(obs["generated"], str), f"Bad historical output for {key}")
    require(len(owners) == inv["observations"], "Unexpected observation count")
    require(len(counts) == inv["sources"], "Unexpected source count")
    lines = (bank / "sources.tsv").read_text(encoding="utf8").splitlines()
    expected = [f"{name}\t{counts[name]}\t{len(distinct[name])}" for name in sorted(counts)]
    require(expected == lines[1:], "Mismatch between sources.tsv and observations")
    traced_items = {key: None for key, _, _ in traces}
    for name, entry in recovery.get("rank_independent_inputs", {}).items():
        if entry["status"] == "new":
            require(len(distinct[f"partial/{name}"]) == entry["unique_prompts"]
                    and entry["leader"] in distinct[f"seed_batch/{name}"] & set(traced_items),
                    f"Missing proof inputs for {name}")
    for name, entry in recovery.get("verified_prefixes", {}).items():
        seeds = distinct["seed_batch/" + name]
        prefix = distinct["partial/" + name]
        save = distinct[f"exploration/{name}.json"]
        require(entry["earliest_parent"] in seeds & save and seeds.isdisjoint(prefix)
                and len(prefix) == entry["size"] and len(seeds) == entry["source_batch"]
                and len(prefix & save) == entry["present_in_ranking"],
                f"Incomplete prefix evidence for {name}")
    rank_strings = {key: None for src, keys in record_order.items() if src.startswith("exploration/")
                    for key in keys}
    categories = ("unknown", "miss", "hit", "mixed")
    labels, flags, items = Counter(), Counter(), Counter()
    for q in read_jsonl(bank / "questions.jsonl.gz"):
        key = q["uid"]
        if key in traced_items:
            traced_items[key] = q["id"]
        if key in rank_strings:
            rank_strings[key] = q["prompt"]
        require(q["refs"], f"No source for {key}")
        for idx in q["refs"]:
            require(type(idx) is int and 0 <= idx < len(owners) and owners[idx] == key,
                    f"Duplicate or mismatched observation for {key}")
            owners[idx] = None
        status = categories[marks.get(key, 0)]
        require(q["history"] == status, f"Incorrect historical status for {key}")
        labels[status, q["eligible"]] += 1
        items[q["id"], q["eligible"]] += 1
        tags = set(q["flags"])
        require(q["eligible"] == (tags <= {"other_target", "indirect_clue", "template_only"})
                and q["strict"] == (tags <= {"other_target", "template_only"})
                and q["global_clean"] == (not tags), f"Flag disagreement for {key}")
        if not q["eligible"]:
            flags.update(tags)

    if (bank / "search_counts.json").is_file():
        verify_coverage(bank, distinct, traces, traced_items)
    del distinct
    for tag, proof in audits.items():
        inputs = record_order[f"recovered/{tag}"]
        ranks = record_order[f"exploration/{tag}.json"]
        require(len(inputs) == len(set(inputs)) == proof["seen"], f"Bad recovered set {tag}")
        require(len(ranks) == proof["covered"] == proof["retained"] and set(ranks) <= set(inputs),
                f"Missing retained prompts in {tag}")
        seq = [rank_strings[k] for k in ranks]
        encoded = json.dumps(seq, ensure_ascii=False, separators=(",", ":")).encode()
        require(hashlib.sha256(encoded).hexdigest() == proof["ordered_strings_sha256"],
                f"Original input order changed in {tag}")
        offset, hits = 0, 0
        ranked = set(ranks)
        history = []
        for size in proof["batch_sizes"]:
            require(size > 0, f"Empty round in {tag}")
            hits += sum(uid in ranked for uid in inputs[offset:offset + size])
            offset += size
            history.append(hits)
        needed = proof.get("required_per_round", [proof["frontier"]] * len(history))
        require(offset == len(inputs) and history == proof["intersections"]
                and len(needed) == len(history) and all(n >= m > 0 for n, m in zip(history, needed)),
                f"Insufficient ranking coverage in {tag}")
    require(not any(owners), "Unreferenced observations")
    require(dict(flags) == inv["excluded_tags_nonexclusive"], "Incorrect exclusion counts")
    require(inv["historical_correctness"] == {
        name: {str(b).lower(): labels[name, b] for b in (True, False)} for name in categories
    }, "Incorrect breakdown of original labels")
    require(inv["by_item"] == {
        item: {"evaluated_inputs": items[item, True], "archive_only": items[item, False]}
        for item in {item for item, _ in items}
    }, "Incorrect item breakdown")


def show_source(bank, source, predictions=None):
    """Emit the original inputs alongside the logged outputs in that source's original order."""
    rows = [r for r in read_jsonl(bank / "observations.jsonl.gz") if r["source"] == source]
    require(rows, f"Source not found in sources.tsv: {source}")
    keys = {r["uid"] for r in rows}
    questions = {r["uid"]: r for r in read_jsonl(bank / "questions.jsonl.gz") if r["uid"] in keys}
    results = {}
    if predictions is not None:
        gold = {r["id"]: r for r in json.loads((EXP / "qwen2_open_recall_questions.json").read_text())["items"]}
        splits = {r["split"] for r in questions.values() if r["eligible"]}
        for split in splits:
            for pred in read_jsonl(predictions / f"{split}.jsonl.gz"):
                key = pred["uid"]
                if key not in keys:
                    continue
                require(key not in results and questions[key]["split"] == split,
                        f"Duplicate or misplaced result for {key}")
                require(set(pred["outputs"]) == set(COLUMNS), f"Missing model for {key}")
                item = gold[questions[key]["id"]]
                aliases = tuple(normalize(a) for a in item["aliases"])
                words = tuple(a + " " for a in aliases)
                results[key] = {"canonical": item["canonical"], "outputs": pred["outputs"]}
                for output in pred["outputs"].values():
                    text = normalize(output["generated"])
                    output.update(correct=text.startswith(aliases),
                                  whole_word_correct=(text + " ").startswith(words))
        require(results.keys() == {k for k, q in questions.items() if q["eligible"]},
                "Incomplete source predictions")
    for row in rows:
        q = questions[row["uid"]]
        extra = results.get(row["uid"], {})
        print(json.dumps({"id": q["id"], "prompt": q["prompt"], "split": q["split"],
                          "flags": q["flags"], **row, **extra}, ensure_ascii=False))


def cohorts(q, item):
    yield "all_eligible"
    yield "split/" + q["split"]
    if q["split"] == "rank":
        return
    yield "history"
    yield "item/" + q["id"]
    if "template_only" not in q["flags"]:
        yield "history_without_templates"
    yield "group/" + item["group"]
    yield "prior/" + q["history"]
    yield "origin/" + q["origin"].split(":")[0]
    if q.get("set"):
        yield "set/" + q["set"]
    if q["global_clean"]:
        yield "global_clean"
    if q["strict"]:
        yield "strict"
    if item["gold_status"] == "verified":
        yield "verified"
    if q["history"] != "unknown":
        yield "prior_labeled"


def early_sweep(bank):
    source = "earlier/no_candidates_search"
    return {r["uid"]: r for r in read_jsonl(bank / "observations.jsonl.gz")
            if r["source"] == source}


def score(bank, folder, fixed_only=False, examples=None):
    gold_file = EXP / "qwen2_open_recall_questions.json"
    gold = {v["id"]: v for v in json.loads(gold_file.read_text())["items"]}
    aliases = {k: tuple(normalize(a) for a in v["aliases"]) for k, v in gold.items()}
    require(all(a for names in aliases.values() for a in names), "Empty gold alias")
    words = {k: tuple(a + " " for a in v) for k, v in aliases.items()}
    fixed = {v["uid"]: v for v in json.loads((bank / "fixed39.json").read_text())}
    require(len(fixed) == 39, "Missing singleton results")
    inv = json.loads((bank / "inventory.json").read_text())
    sources = {}
    sweep = {} if fixed_only else early_sweep(bank)
    if not fixed_only:
        for split in inv["by_split"]:
            if split != "archive_only":
                sources[split] = read_jsonl(folder / f"{split}.jsonl.gz")
    totals, hits, boundary = Counter(), defaultdict(Counter), defaultdict(Counter)
    singleton = defaultdict(dict)
    batches = defaultdict(Counter)
    observed, uids = Counter(), set()
    for q in read_jsonl(bank / "questions.jsonl.gz"):
        key, k, split = q["uid"], q["id"], q["split"]
        require(k in gold, f"Unknown item {k}")
        digest = hashlib.sha256((k + "\0" + q["prompt"]).encode()).hexdigest()[:24]
        require(key == digest and key not in uids, f"Bad or duplicate UID {key}")
        uids.add(key)
        observed[split] += 1
        require(q["eligible"] == (split != "archive_only"), f"Invalid split for {key}")
        sample = None
        if key in sweep and examples is not None:
            trace = sweep[key]
            sample = {"uid": key, "id": k, "row": trace["row"], "prompt": q["prompt"],
                      "historical_target": trace["meta"]["target"],
                      "historical_output": trace["generated"],
                      "historical_correct": trace["reported_correct"],
                      "canonical": gold[k]["canonical"], "flags": q["flags"],
                      "eligible": q["eligible"], "outputs": {}}
            examples[key] = sample
        if not q["eligible"]:
            continue
        require(not set(q["flags"]) - {"other_target", "indirect_clue", "template_only"},
                f"Unexpected flags for {key}")
        p = " " + normalize(q["prompt"]) + " "
        require(not any(" " + a in p for a in words[k]), f"Answer in input {key}")
        if fixed_only:
            if split != "fixed39":
                continue
            row = fixed[key]
        else:
            row = next(sources[split], None)
            require(row and row["uid"] == key, f"Missing or misordered result for {key}")
        require(set(row["outputs"]) == set(COLUMNS), f"Missing model for {key}")
        names = tuple(cohorts(q, gold[k]))
        if key in sweep:
            names += ("early_sweep",)
        totals.update(names)
        for model in COLUMNS:
            result = row["outputs"][model]
            size = result.get("batch_size") if not fixed_only else 1
            require(isinstance(size, int) and size > 0, f"Invalid batch size {key}")
            batches[model][size] += 1
            raw = result["generated"]
            text = normalize(raw)
            prefix = text.startswith(aliases[k])
            whole = (text + " ").startswith(words[k])
            if sample is not None:
                sample["outputs"][model] = {"generated": raw, "correct": prefix,
                                            "whole_word_correct": whole}
            if prefix:
                hits[model].update(names)
            if whole:
                boundary[model].update(names)
            if split == "fixed39":
                original = fixed[key]
                ref = original["outputs"][model]
                require(original["prompt"] == q["prompt"] and original["id"] == k
                        and original["prompt_index"] == q["index"] and size == 1
                        and raw == ref["generated"] and prefix == ref["correct"],
                        f"Singleton disagreement for {key}, {model}")
                singleton[model, k][q["index"]] = (prefix, text)
    require(observed == Counter(inv["by_split"]), "Unexpected archive counts")
    require(len(uids) == inv["uids"], "Incomplete archive")
    for name, stream in sources.items():
        require(next(stream, None) is None, f"Extra predictions for {name}")
    require(totals["split/fixed39"] == 39, "Wrong number of fixed prompts")
    if not fixed_only:
        require(totals["all_eligible"] == len(uids) - observed["archive_only"],
                "Not all eligible inputs have outputs")
    output = {
        "sha256": {
            "questions": sha256(bank / "questions.jsonl.gz"),
            "observations": sha256(bank / "observations.jsonl.gz"),
            "gold": sha256(gold_file),
            "predictions": {s: sha256(folder / f"{s}.jsonl.gz") for s in sources},
        },
        "counts": dict(totals),
        "models": {},
    }
    for model in COLUMNS:
        cells = {}
        for key, n in totals.items():
            count = hits[model][key]
            cells[key] = {"correct": count, "total": n, "accuracy": count / n,
                          "whole_word_correct": boundary[model][key]}
        consistency = {}
        for k in gold:
            three = singleton[model, k]
            require(set(three) == {0, 1, 2}, f"Missing phrasing for {k}")
            flags = [three[i][0] for i in range(3)]
            consistency[k] = {
                "correct": flags,
                "all_correct": all(flags),
                "same_correctness": len(set(flags)) == 1,
                "same_normalized_output": len({s for _, s in three.values()}) == 1,
            }
        item_mean = sum(cells["item/" + k]["accuracy"] for k in gold) / len(gold)
        output["models"][model] = {
            "metrics": cells, "item_macro_accuracy": item_mean,
            "fixed39_consistency": consistency,
            "batch_size_histogram": dict(sorted(batches[model].items())),
        }
    if sweep and examples is not None:
        require(len(sweep) == len(examples) == 130 and totals["early_sweep"] == 120,
                "Changed historical sweep")
        ordered = {key: examples[key] for key in sweep}
        examples.clear()
        examples.update(ordered)
    return output


def markdown(stats):
    rows = ["# Results by prompt and target", "",
            "Each entry gives correct generations over eligible inputs. "
            "The item mean gives each of the 13 targets equal weight.", "",
            "| Set | 0.5B | 1.7B | 3B | 7B |", "| --- | ---: | ---: | ---: | ---: |"]
    models = list(stats["models"].values())

    def line(name, values):
        rows.append("| " + " | ".join([name, *values]) + " |")

    def metric(label, key, whole=False):
        if key not in stats["counts"]:
            return
        vals = []
        for model in models:
            cell = model["metrics"][key]
            n = cell["total"]
            k = cell["whole_word_correct" if whole else "correct"]
            vals.append(f"{k:,}/{n:,} ({100*k/n:.2f}%)")
        line(label, vals)

    metric("**Recovered history**", "history")
    line("Mean across targets", [f"{100*m['item_macro_accuracy']:.2f}%" for m in models])
    for title, group in [
        ("Common targets", "group/common"), ("Rare targets", "group/rare"),
        ("Excluding bare templates", "history_without_templates"),
        ("Verified mappings", "verified"), ("No cross-target terms or indirect names", "global_clean"),
        ("Previously marked wrong", "prior/miss"), ("Previously marked correct", "prior/hit"),
        ("Mixed prior labels", "prior/mixed"), ("No prior label", "prior/unknown"),
        ("Eligible inputs in the early 130-miss sweep", "early_sweep"),
        ("Initial 39", "set/initial"), ("Tuned", "set/primary"), ("Rewordings", "set/reworded"),
        ("Tuned plus rewordings", "split/fixed39"),
        ("Separate suffix diagnostic", "split/rank"), ("All eligible inputs", "all_eligible"),
    ]:
        metric(title, group)
    metric("History with a word boundary", "history", True)
    rows.extend(["", "## Recovery by word", "",
                 "| Target | 0.5B | 1.7B | 3B | 7B |", "| --- | ---: | ---: | ---: | ---: |"])
    for item in json.loads((EXP / "qwen2_open_recall_questions.json").read_text())["items"]:
        metric(item["canonical"], "item/" + item["id"])
    rows.extend(["", "## Consistency on the fixed 39 inputs", "",
                 "These diagnostics count targets. Three wrong predictions can have the same "
                 "correctness. No agreement statistic is used to select a prediction.", "",
                 "| Criterion | 0.5B | 1.7B | 3B | 7B |", "| --- | ---: | ---: | ---: | ---: |"])
    for title, key in [("All three correct", "all_correct"),
                       ("Same correctness", "same_correctness"),
                       ("Identical normalized text", "same_normalized_output")]:
        line(title, [str(sum(v[key] for v in m["fixed39_consistency"].values())) + "/13" for m in models])
    rows.extend(["", "## Whole-word check", "",
                 "The original scorer accepts a normalized prefix. The check below also requires "
                 "a word boundary after an accepted name. It uses the same generation.", "",
                 "| Target | 0.5B | 1.7B | 3B | 7B |", "| --- | ---: | ---: | ---: | ---: |"])
    metric("Recovered history", "history", True)
    means = []
    for model in models:
        items = [cell for key, cell in model["metrics"].items() if key.startswith("item/")]
        means.append(sum(cell["whole_word_correct"] / cell["total"] for cell in items) / len(items))
    line("Mean across targets", [f"{100*avg:.2f}%" for avg in means])
    for item in json.loads((EXP / "qwen2_open_recall_questions.json").read_text())["items"]:
        metric(item["canonical"], "item/" + item["id"], True)
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--predictions", type=Path, default=BANK / "predictions")
    parser.add_argument("--pack", type=Path, help="Parent of split directories with 05/17/3/7.jsonl")
    parser.add_argument("--fixed-only", action="store_true")
    parser.add_argument("--with-predictions", action="store_true",
                        help="Include the four fresh continuations for each eligible --show-source row")
    parser.add_argument("--show-source", help="Dump the original records for one source in sources.tsv")
    parser.add_argument("--write", type=Path, help="Directory for summary.json and RESULTS.md")
    args = parser.parse_args()
    if args.with_predictions and not args.show_source:
        parser.error("--with-predictions requires --show-source")
    if args.show_source:
        if args.fixed_only or args.pack or args.write:
            parser.error("--show-source cannot be combined with scoring options")
        show_source(args.bank, args.show_source, args.predictions if args.with_predictions else None)
        return
    if args.fixed_only and args.write:
        parser.error("--write requires a complete evaluation")
    verify_sources(args.bank)
    if args.pack and args.fixed_only:
        parser.error("--pack requires the full dataset")
    if args.pack:
        args.predictions.mkdir(parents=True, exist_ok=True)
        pack(args.bank, args.pack, args.predictions)
    examples = {}
    stats = score(args.bank, args.predictions, args.fixed_only, examples)
    if args.fixed_only:
        print({k: v["metrics"]["split/fixed39"]["correct"] for k, v in stats["models"].items()})
        return
    rendered = markdown(stats)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        if examples:
            (args.write / "early130.json").write_text(
                json.dumps(list(examples.values()), ensure_ascii=False, indent=2) + "\n",
                encoding="utf8")
        (args.write / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
        (args.write / "RESULTS.md").write_text(rendered, encoding="utf8")
    print(rendered)


if __name__ == "__main__":
    main()
