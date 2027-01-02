"""Causal, same-recording context for post-editing, independent of answer keys."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

HISTORY_SENTENCES = 20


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


def contexts(dataset, hyps, prior_path):
    """Return the IDs and text of up to 20 previous transcripts in recording order."""
    prior = load_prior(prior_path, dataset, hyps)
    groups = defaultdict(list)
    for uid in prior:
        group, index = position(dataset, uid)
        groups[group].append((index, uid))
    for group in groups.values():
        group.sort()
    result = {}
    for uid in hyps:
        group, index = position(dataset, uid)
        ids = [p for ix, p in groups[group] if ix < index][-HISTORY_SENTENCES:]
        result[uid] = (ids, "\n".join(prior[p] for p in ids))
    return result
