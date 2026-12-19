# Verify once-per-meaning free continuations on 13 targets and trace them to the recovered prompt archive.
# Same 1,068 continuations, with answers allowed anywhere in the generated text.
# Model             Start only   Answer   Any mention   Tuned 13   Other 254   Reviewed
# Qwen2-0.5B            26/267   26/267        26/267      13/13      13/254     25/256
# Qwen3-1.7B-Base       17/267   20/267        23/267       3/13      17/254     18/256
# Qwen2.5-3B            18/267   20/267        24/267       3/13      17/254     20/256
# Qwen2.5-7B            28/267   29/267        32/267       5/13      24/254     28/256
"""Check the bank and score already decoded text. No model imports or requests."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import unicodedata

EXP = Path(__file__).resolve().parents[1]
BANK = EXP / "qwen_recall_history"
MODELS = {"05": "Qwen2-0.5B", "17": "Qwen3-1.7B-Base", "3": "Qwen2.5-3B", "7": "Qwen2.5-7B"}
ARCHIVE = "eef32a216355837f7ebfd407ed8bb959d6fa31a8"

BASELINE = "0f56739bc89b6732fe4b85c92e9929ed6aac8ac4"
TUNED = EXP / "qwen2_strict_prompts.json"

# Preserve the ten pre-existing flags and report the later Rufina exclusion separately.
RUFINA_UID = "8c1a066f1063b407fdb29f98"
REVIEW_NOTE = "Rufina 更直接对应的拉丁语阳性名是 Rufinus，原目标词为 Rufus。"


def normalized(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub("[^a-z0-9]+", " ", text.lower()).strip()


def prose(text):
    text = text.translate(str.maketrans("’‘”“", "''\"\""))
    return " ".join(text.split()).lower()


class Grouper:
    """Index a source passage by its last characters, then classify other clues in order."""

    def __init__(self, policy):
        self.rules = {}
        self.default = {}
        self.anchors = defaultdict(lambda: defaultdict(dict))
        self.expected = {}
        self.actual = Counter()
        for target, rules in policy["clues"].items():
            self.rules[target] = [(name, re.compile(rx)) for name, rx in rules if rx]
            self.default[target], = [name for name, rx in rules if not rx]
        for target, places in policy["passages"].items():
            for name, length, digest, count in places:
                group = self.anchors[target][length]
                if digest in group:
                    raise ValueError(f"Repeated passage marker {target}/{digest}")
                group[digest] = name
                self.expected[target, digest] = count

    def assign(self, item):
        target, prompt = item["id"], item["prompt"]
        if target in self.anchors:
            tail = prose(prompt)
            for length, digests in self.anchors[target].items():
                code = hashlib.sha256(tail[-length:].encode()).hexdigest()[:16]
                if code in digests:
                    self.actual[target, code] += 1
                    return digests[code]
        text = normalized(re.sub("[’“”‘–—]", " ", prompt))
        for name, pattern in self.rules[target]:
            if pattern.search(text):
                return name
        return self.default[target]


def exclude(q):
    if not q["eligible"]:
        return "previous_control"
    if "other_target" in q["flags"]:
        return "other_target"
    if "template_only" in q["flags"]:
        return "template_only"
    if q["id"] == "apomorphine" and "morphine" in q["prompt"].lower():
        return "overlapping_root"
    return None


def check(predicate, message):
    if not predicate:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prompt_id(q):
    return sha((q["id"] + "\0" + q["prompt"]).encode())[:24]


def profile(archive, policy, questions):
    classifier = Grouper(policy)
    groups = {(q["id"], q["relation"]): q["uid"] for q in questions}
    picked = {q["uid"]: q for q in questions}
    seen = set()
    first_refs = {}
    hit_refs = {}
    shortest = {}
    rows = {uid: Counter() for uid in picked}
    dropped = Counter()
    counts = Counter()
    controls = {x["uid"]: x for x in policy["control_index"]}
    for line in archive:
        raw = json.loads(line)
        counts["total"] += 1
        uid = raw["uid"]
        reason = exclude(raw)
        if uid in controls:
            example = controls.pop(uid)
            check(example["id"] == raw["id"] and reason, f"Control mismatch {uid}")
        if reason:
            dropped[reason] += 1
            continue
        target = raw["id"]
        key = (target, classifier.assign(raw))
        dest = groups[key]
        counts["grouped"] += 1
        if raw["split"] == "rank":
            rows[dest]["score_only"] += 1
        else:
            rows[dest][raw["history"]] += 1
        if raw["split"] != "rank" and raw["history"] == "hit":
            rank = (len(raw["prompt"]), uid)
            if dest not in shortest or rank < shortest[dest]:
                shortest[dest] = rank
        if uid in picked:
            q = picked[uid]
            check(uid == dest and uid not in seen and q["prompt"] == raw["prompt"]
                  and q["id"] == target and q["prior"] == raw["history"]
                  and q["split"] == raw["split"] and raw["split"] != "rank",
                  f"Representative has wrong provenance {uid}")
            seen.add(uid)
            first_refs[raw["refs"][0]] = q
            if q["prior"] == "hit":
                for ref in raw["refs"]:
                    hit_refs[ref] = q
    check(not controls, f"Missing controls {list(controls)}")
    check(seen == set(picked), f"Missing representatives {set(picked) - seen}")
    check(classifier.actual == Counter(classifier.expected), "Passage counts changed")
    counts["passage_inputs"] = sum(classifier.actual.values())
    counts["positions"] = len(classifier.actual)
    counts["groups"] = len(groups)
    counts["excluded"] = dict(sorted(dropped.items()))
    for uid, (_, best) in shortest.items():
        if picked[uid].get("selection") != "tuned13":
            check(best == uid, f"Expected the shortest historical hit {best}, got {uid}")
    return dict(counts), rows, first_refs, hit_refs


def verify_selection(table):
    """Check all 13 verbatim prompts and the preference within every frozen group."""
    check(table["baseline_commit"] == BASELINE, "Wrong baseline")
    tuned = TUNED.read_bytes()
    check(sha(tuned) == table["tuned_sha256"], "Edited tuned prompts")
    original = {q["id"]: q["prompts"][0] for q in json.loads(tuned)["items"]}
    selected = {q["id"]: q["prompt"] for q in table["items"] if q.get("selection") == "tuned13"}
    check(len(original) == 13 and original == selected, "Missing or edited 13/13 prompt")
    labels = Counter()
    for q in table["items"]:
        label = q.get("selection")
        labels[label] += 1
        expected = "tuned13" if original[q["id"]] == q["prompt"] else (
            "hit05" if q["variants"]["hit"] else None
        )
        check(label == expected and (label is not None) == (q["prior"] == "hit"),
              f"Historical hit preference violated for {q['uid']}")
    check(labels == {None: 241, "tuned13": 13, "hit05": 13}, "Wrong selection counts")


def verify_baseline(questions):
    path = f"{BASELINE}:exp/qwen_recall_history/questions.json"
    previous = json.loads(subprocess.check_output(["git", "show", path], cwd=EXP.parent))
    check(len(questions) == len(previous["items"]), "Group count changed")
    changed = 0
    for old, q in zip(previous["items"], questions):
        check(all(old.get(k) == q.get(k) for k in ("id", "relation", "variants", "flag", "note")),
              f"Changed the grouping or exclusions for {q['uid']}")
        if old["uid"] == q["uid"]:
            check(old == {k: v for k, v in q.items() if k != "selection"},
                  f"Edited retained item {q['uid']}")
        else:
            check(q.get("replaces") == old["uid"] and q["prior"] == "hit",
                  f"Wrong replacement for {old['uid']}")
            changed += 1
    check(changed == 25, "Unexpected number of replacements")
    path = f"{ARCHIVE}:exp/qwen_recall_history/fixed39.json"
    fixed = json.loads(subprocess.check_output(["git", "show", path], cwd=EXP.parent))
    tuned = {q["uid"]: q["prompt"] for q in fixed if q["prompt_index"] == 0}
    check(tuned == {q["uid"]: q["prompt"] for q in questions if q.get("selection") == "tuned13"},
          "Tuned inputs differ from the original four-model run")


def verify_bank(bank, gold_path, archive=False):
    policy_path = bank / "grouping.json"
    table = json.loads((bank / "questions.json").read_bytes())
    policy = json.loads(policy_path.read_bytes())
    gold = {q["id"]: q for q in json.loads(gold_path.read_bytes())["items"]}
    check(table["archive_commit"] == policy["archive_commit"] == ARCHIVE, "Bad archive")
    check(table["grouping_sha256"] == sha(policy_path.read_bytes()), "Grouping changed")
    check(table["gold_sha256"] == sha(gold_path.read_bytes()), "Gold changed")
    questions = table["items"]
    verify_selection(table)
    check(len(questions) == table["counts"]["groups"] == 267, "Bad group count")
    check(len({q["prompt"] for q in questions}) == len(questions), "Repeated prompt")
    check(len({q["uid"] for q in questions}) == len(questions), "Repeated UID")
    keys = {(q["id"], q["relation"]) for q in questions}
    check(len(keys) == len(questions), "Repeated target and relation")
    check({q["id"] for q in questions} == set(gold) == set(policy["clues"]), "Wrong targets")
    check(not ({q["uid"] for q in questions} & {x["uid"] for x in policy["control_index"]}),
          "An incompatible control was selected")
    aliases = {" " + normalized(a) + " " for q in gold.values() for a in q["aliases"]}
    check("  " not in aliases, "Empty alias")
    classifier = Grouper(policy)
    for q in questions:
        uid, target, p = q["uid"], q["id"], q["prompt"]
        check(uid == prompt_id(q), f"Changed prompt {uid}")
        check(classifier.assign(q) == q["relation"], f"Wrong family {uid}")
        check(isinstance(q["summary"], str) and q["summary"].strip(), f"Missing label {uid}")
        check(q["kind"] in {"passage", "clue", "indirect", "broad"}, f"Bad kind {uid}")
        check(q.get("flag") in {None, "review", "invalid"}, f"Unknown flag {uid}")
        check(q["variants"][q["prior"]] > 0, f"Representative not counted {uid}")
        clean = " " + normalized(p) + " "
        check(not any(a in clean for a in aliases), f"An answer appears in {uid}")
        check(not re.search(policy["fragments"][target], clean), f"Target fragment in {uid}")
        # A historical completion ends with a standalone empty "Answer:" field.
        # Inspect the full prompt above for aliases, including anything after a label.
        body = p.removesuffix("\nAnswer:")
        check(not re.search(r"(?im)^\s*(?:choices?|options?|candidates?|answers?|"
                            r"questions?|examples?|spelling hint|canonical answer text)\s*[:#]", body),
              f"Control prompt {uid}")
    check(sum(sum(q["variants"].values()) for q in questions) == table["counts"]["grouped"],
          "Variant counts differ")
    if archive:
        verify_baseline(questions)
        path = f"{ARCHIVE}:exp/qwen_recall_history/questions.jsonl.gz"
        data = subprocess.check_output(["git", "show", path], cwd=EXP.parent)
        check(sha(data) == policy["archive_sha256"], "Historical file changed")
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            counts, groups, refs, hit_refs = profile(stream, policy, questions)
        missing_hits = {q["uid"] for q in questions if q["prior"] == "hit"}
        source = f"{ARCHIVE}:exp/qwen_recall_history/observations.jsonl.gz"
        data = subprocess.check_output(["git", "show", source], cwd=EXP.parent)
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            for i, line in enumerate(stream):
                if i not in refs and i not in hit_refs:
                    continue
                original = json.loads(line)
                if i in hit_refs:
                    q = hit_refs[i]
                    check(original["uid"] == q["uid"], f"Wrong hit reference at {i}")
                    if grade(original.get("generated") or "", gold[q["id"]]["aliases"])["whole_word"]:
                        missing_hits.discard(q["uid"])
                if i in refs:
                    q = refs.pop(i)
                    check((q["uid"], q["source"], q["source_row"])
                          == (original["uid"], original["source"], original.get("row")),
                          f"Source record mismatch at {i}")
        check(not refs, "Missing source records")
        check(not missing_hits, f"No stored whole-word hit for {missing_hits}")
        check(counts == table["counts"], f"Source counts differ {counts}")
        for q in questions:
            check(Counter(q["variants"]) == groups[q["uid"]], f"Regrouping failed {q['uid']}")
        print("Historical coverage", counts)
    return questions, gold


# Some models turn a continuation into a quiz. A bare option label is ambiguous
# within the eight-token budget. Keep such mentions separate from direct answers.
OPTION_START = re.compile(r"^[\s_.:：]*(?:[A-H][.)、]|\([A-H]\))\s+", re.IGNORECASE)
METRICS = ("prefix", "whole_word", "answer", "mention")


def answer_words(text):
    # Discard accent marks, but keep curly quotes and dashes as word breaks.
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in folded if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", plain))


def grade(text, aliases):
    r"""Check only the newly generated text. The label filter is specific to this bank.

    >>> grade("the Roman poet Horace. The O", ["Horace"])
    {'prefix': False, 'whole_word': False, 'answer': True, 'mention': True}
    >>> grade("____\nA. Horace\nB", ["Horace"])
    {'prefix': False, 'whole_word': False, 'answer': False, 'mention': True}
    >>> grade(":\n\na. apomorphine\n2", ["apomorphine"])
    {'prefix': False, 'whole_word': False, 'answer': False, 'mention': True}
    >>> grade("William Rufus", ["Rufus"])["answer"]
    True
    >>> grade("the State Duma", ["Dumas", "State Dumas"])["mention"]
    False
    >>> grade("Sardurian", ["Sarduri"])["answer"]
    False
    >>> grade("the novel Wylder’s Hand", ["Wylder's Hand"])["answer"]
    True
    >>> grade("poet—Horace", ["Horace"])["answer"]
    True
    >>> grade("the Hôtel des Invalides", ["Hotel des Invalides"])["answer"]
    True
    """
    output = normalized(text)
    names = [name for name in map(normalized, aliases) if name]
    # Match contiguous, complete normalized words, including multiword aliases.
    continuation = f" {answer_words(text)} "
    mention = any(f" {name} " in continuation for name in map(answer_words, aliases) if name)
    return {
        # Keep both earlier scores for comparison and the frozen selection audit.
        "prefix": any(output.startswith(name) for name in names),
        "whole_word": any((output + " ").startswith(name + " ") for name in names),
        "answer": mention and not OPTION_START.match(text),
        "mention": mention,
    }


def read_runs(directories, questions, gold):
    items = {q["uid"]: q for q in questions}
    predictions = {uid: {} for uid in items}
    for label in MODELS:
        for folder in directories:
            with (folder / f"{label}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    result = json.loads(line)
                    uid = result["uid"]
                    check(uid in items, f"Unknown output {uid}")
                    check(label not in predictions[uid], f"Duplicate {label}/{uid}")
                    text = result["generated"]
                    scores = grade(text, gold[items[uid]["id"]]["aliases"])
                    predictions[uid][label] = {
                        "generated": text, "batch_size": result["batch_size"], **scores
                    }
    return predictions


def validate_predictions(predictions, questions, gold):
    check(set(predictions) == {q["uid"] for q in questions}, "Different set of UIDs")
    for q in questions:
        uid = q["uid"]
        row = predictions[uid]
        check(set(row) == set(MODELS), f"Missing or extra models for {uid}")
        for label, result in row.items():
            text, size = result["generated"], result["batch_size"]
            check(isinstance(text, str) and type(size) is int and size == 1,
                  f"Invalid response {label}/{uid}")
            scores = grade(text, gold[q["id"]]["aliases"])
            check(all(result[key] is hit for key, hit in scores.items()), f"Wrong score {label}/{uid}")


def summarize(questions, predictions):
    def breakdown(subset):
        counts = Counter(q["id"] for q in subset)
        scores = {}
        for label in MODELS:
            row = {}
            for metric in METRICS:
                hits = Counter(q["id"] for q in subset if predictions[q["uid"]][label][metric])
                macro = sum(hits[key] / counts[key] for key in counts) / len(counts)
                row[metric] = {
                    "hits": sum(hits.values()),
                    "accuracy": round(sum(hits.values()) / len(subset), 8),
                    "macro": round(macro, 8),
                }
            scores[label] = row
        return {"n": len(subset), "n_targets": len(counts), "scores": scores}

    clean = [q for q in questions if "flag" not in q]
    reviewed = [q for q in clean if q["uid"] != RUFINA_UID]
    check(len(clean) == 257 and len(reviewed) == 256, "Unexpected review set")
    review = {"all": questions, "unflagged": clean, "reviewed": reviewed}
    for label in ("tuned13", "hit05", "no_prior_hit"):
        review[f"selection/{label}"] = [
            q for q in questions if q.get("selection", "no_prior_hit") == label
        ]
    review["except_tuned13"] = [q for q in questions if q.get("selection") != "tuned13"]
    review["replaced"] = [q for q in questions if "replaces" in q]
    review["retained"] = [q for q in questions if "replaces" not in q]
    for key in ("kind", "flag", "prior"):
        for value in sorted({q[key] for q in questions if key in q}):
            review[f"{key}/{value}"] = [q for q in questions if q.get(key) == value]
    targets = list(dict.fromkeys(q["id"] for q in questions))
    return {
        "summary": {name: breakdown(rows) for name, rows in review.items()},
        "by_target": {k: breakdown([q for q in questions if q["id"] == k]) for k in targets},
        "by_target_unflagged": {k: breakdown([q for q in clean if q["id"] == k]) for k in targets},
        "by_target_reviewed": {k: breakdown([q for q in reviewed if q["id"] == k]) for k in targets},
        "post_hoc_exclusion": {
            "uid": RUFINA_UID, "reason": REVIEW_NOTE, "name_for_this_clue": "Rufinus",
        },
    }


def print_summary(metrics):
    print(f"{'Group':<22}{'Inputs':>8}", *(f"{m:>10}" for m in MODELS))
    for kind in ("summary", "by_target"):
        for name, row in metrics[kind].items():
            hits = ["/".join(str(m[key]["hits"]) for key in ("whole_word", "answer", "mention"))
                    for m in row["scores"].values()]
            print(f"{name:<22}{row['n']:>8}", *(f"{pair:>10}" for pair in hits))
    print("Each cell shows whole-word start / direct answer / any mention, out of Inputs.")


def safe(text):
    # Keep the JSON as the lossless record. Prevent spreadsheet formulas in the preview.
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def export_changes(path, questions, predictions, gold):
    """Show every later whole-word mention, including those only in generated options."""
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["目标词", "中文线索", "模型", "模型实际输入", "模型原始续写",
                         "旧开头命中", "新答案命中", "全文提及", "判定说明", "题干备注", "UID"])
        for q in questions:
            for label, model in MODELS.items():
                result = predictions[q["uid"]][label]
                if result["whole_word"] or not result["mention"]:
                    continue
                text = result["generated"]
                if result["answer"]:
                    reason = "目标词前有修饰语或姓名成分，计入答案"
                elif "___" in text or re.search(r"(?m)^\s*B[.)]?(?:\s|$)", text):
                    reason = "模型生成了选择题，未选定答案"
                else:
                    reason = "仅有选项标号，无法确认是否作答"
                writer.writerow([gold[q["id"]]["canonical"], q["summary"], model,
                                 safe(q["prompt"]), safe(text), 0, int(result["answer"]), 1,
                                 reason, q.get("note", ""), q["uid"]])


def export_csv(path, questions, predictions, gold):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        header = ["目标词", "中文线索", "类别", "备注", "模型实际输入", "目标词及别名"]
        for name in MODELS.values():
            header += [name, name + " 答案命中", name + " 全文提及", name + " 旧开头命中"]
        writer.writerow(header + ["原判分", "来源", "行", "UID", "选题依据", "上一版 UID"])
        for q in questions:
            target = gold[q["id"]]
            note = REVIEW_NOTE if q["uid"] == RUFINA_UID else q.get("note", "")
            row = [target["canonical"], q["summary"], q["kind"], note,
                   safe(q["prompt"]), " / ".join(target["aliases"])]
            for label in MODELS:
                result = predictions[q["uid"]][label]
                row += [safe(result["generated"]), int(result["answer"]),
                        int(result["mention"]), int(result["whole_word"])]
            reason = {"tuned13": "13 道原题", "hit05": "其他历史命中"}.get(
                q.get("selection"), "无历史命中，沿用原题"
            )
            writer.writerow(row + [q["prior"], q["source"], q["source_row"], q["uid"],
                                   reason, q.get("replaces", q["uid"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--gold", type=Path, default=EXP / "qwen2_open_recall_questions.json")
    parser.add_argument("--verify-archive", action="store_true", help="Regroup the original Git snapshot")
    parser.add_argument("--bank-only", action="store_true", help="Check input data without outputs")
    parser.add_argument("--runs", nargs="+", type=Path, help="Directories of disjoint worker outputs")
    parser.add_argument("--results", type=Path, help="Read this result file, or create it with --runs")
    parser.add_argument("--csv", type=Path, help="Create a spreadsheet preview of all the responses")
    parser.add_argument("--changes-csv", type=Path, help="Export later mentions for review")
    args = parser.parse_args()
    questions, gold = verify_bank(args.bank, args.gold, archive=args.verify_archive)
    print("Checked", len(questions), "prompts for", len(gold), "targets")
    if args.bank_only:
        if args.runs or args.csv or args.changes_csv or args.results:
            parser.error("--bank-only cannot be used to read or write model outputs")
        return
    digest = sha((args.bank / "questions.json").read_bytes())
    if args.runs:
        if not args.results:
            parser.error("Specify a new --results file with --runs")
        preds = read_runs(args.runs, questions, gold)
        validate_predictions(preds, questions, gold)
        metrics = summarize(questions, preds)
        out = dict(questions_sha256=digest, models=MODELS, metrics=metrics, predictions=preds)
        with args.results.open("x", encoding="utf-8") as file:
            json.dump(out, file, ensure_ascii=False, indent=2)
            file.write("\n")
    else:
        data = json.loads((args.results or args.bank / "results.json").read_bytes())
        check(data["questions_sha256"] == digest and data["models"] == MODELS, "Wrong input set")
        preds = data["predictions"]
        validate_predictions(preds, questions, gold)
        metrics = summarize(questions, preds)
        check(metrics == data["metrics"], "Stored metrics disagree with raw responses")
    print_summary(metrics)
    if args.csv:
        export_csv(args.csv, questions, preds, gold)
    if args.changes_csv:
        export_changes(args.changes_csv, questions, preds, gold)


if __name__ == "__main__":
    main()
