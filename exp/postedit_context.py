"""Causal, same-recording context for post-editing, independent of answer keys."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_WINDOW = "prev20"
WINDOWS = (
    "none",
    "prev5",
    "prev20",
    "full",
    "related",
    "prev1",
    "prev3",
    "prev8",
    "prev12",
    "related3",
    "related8",
    "edges",
    "paragraph",
)
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def position(dataset: str, uid: str) -> tuple[str, int]:
    """Use the Table 2 chapter or earnings-call key and numeric segment order."""
    if dataset not in {"LS-clean", "LS-other", "SPGI-val"}:
        raise ValueError("Unsupported context dataset")
    match = re.fullmatch(r"(\d+-\d+)-(\d+)" if dataset.startswith("LS-") else r"([0-9A-Za-z_]+)-(\d+)", uid)
    if not match:
        raise ValueError("Invalid context ID")
    return match[1], int(match[2])


def validate_line(text: str):
    if not isinstance(text, str) or not text.strip() or len(text) > 16384 or len(text.splitlines()) != 1:
        raise ValueError("Expected one line of prior transcript")


def load_prior(path: Path, dataset: str, current_ids) -> dict[str, str]:
    """Accept only a disjoint, prior-only projection. No target or future rows."""
    last = {}
    blocked = set()
    for uid in current_ids:
        group, idx = position(dataset, uid)
        if (group, idx) in blocked:
            raise ValueError("Duplicate current position")
        blocked.add((group, idx))
        last[group] = max(idx, last.get(group, -1))
    prior = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"id", "text"} or not isinstance(row["id"], str):
                raise ValueError("Expected only id and text in prior transcript")
            group, idx = position(dataset, row["id"])
            if (group, idx) in blocked or idx >= last.get(group, -1):
                raise ValueError("Duplicate, evaluated or out-of-scope prior row")
            validate_line(row["text"])
            prior[row["id"]] = row["text"]
            blocked.add((group, idx))
    return prior


def related(lines, hyp, count):
    """Rank only earlier lines by BM25 on the uncorrected input. Reassemble in time order."""
    terms = set(TOKEN.findall(hyp.casefold()))
    bags = [Counter(TOKEN.findall(s.casefold())) for _, s in lines]
    lengths = [sum(b.values()) for b in bags]
    mean = sum(lengths) / len(lines) or 1
    df = Counter(t for bag in bags for t in bag if t in terms)

    def score(i):
        scale = 1.2 * (0.25 + 0.75 * lengths[i] / mean)
        return sum(
            math.log1p((len(lines) - df[t] + 0.5) / (df[t] + 0.5)) * freq * 2.2 / (freq + scale)
            for t, freq in bags[i].items()
            if t in terms
        )

    best = sorted(range(len(lines)), key=lambda i: (score(i), i), reverse=True)[:count]
    return [lines[i] for i in sorted(best)]


def contexts(dataset, hyps, prior_path, window):
    """Return source IDs and actual text for each input. Never feed generated text back."""
    if window not in WINDOWS:
        raise ValueError("Unsupported context window")
    prior = load_prior(prior_path, dataset, hyps)
    groups = defaultdict(list)
    for uid in prior:
        group, index = position(dataset, uid)
        groups[group].append((index, uid))
    for group in groups.values():
        group.sort()
    result = {}
    for uid, hyp in hyps.items():
        group, index = position(dataset, uid)
        lines = [(p, prior[p]) for ix, p in groups[group] if ix < index]
        if window == "none":
            lines = []
        elif window.startswith("prev"):
            lines = lines[-int(window[4:]) :]
        elif window.startswith("related"):
            n = int(window[7:] or "5")
            if len(lines) > n:
                lines = related(lines, hyp, n)
        elif window == "edges" and len(lines) > 6:
            lines = lines[:3] + lines[-3:]
        separator = " " if window == "paragraph" else "\n"
        result[uid] = ([p for p, _ in lines], separator.join(s for _, s in lines))
    return result


def causal_history(dataset, hyps, count=20):
    """Previous frozen four-way hypotheses only. ASRU has no reliable session order."""
    if not isinstance(count, int) or not 0 <= count <= 20:
        raise ValueError("Expected at most 20 earlier utterances")
    if dataset == "ASRU-test":
        return {uid: ([], "") for uid in hyps}
    groups = defaultdict(dict)
    for uid, text in hyps.items():
        if dataset == "TALCS-test":
            match = re.fullmatch(r"([0-9_]+)_(\d+)", uid)
            if not match:
                raise ValueError("Invalid recording ID")
            group, index = match[1], int(match[2])
        else:
            group, index = position(dataset, uid)
        if index in groups[group]:
            raise ValueError("Duplicate current position")
        if text:
            validate_line(text)
        groups[group][index] = (uid, text)
    prev = {}
    for group in groups.values():
        before = []
        for i in sorted(group):
            uid, text = group[i]
            prev[uid] = ([k for k, _ in before], "\n".join(t for _, t in before))
            if text and text.strip() and count:
                before.append((uid, text))
                before = before[-count:]
    return prev
