# 实验目的：仅在离线历史复核中保留旧拼写加分对照，当前评分不调用。
# Legacy β | positions
#        0 |  9/25
#       16 | 25/25
"""Optional evidence feature for existing REFLECT candidate costs. No label inputs."""

from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache


@lru_cache(maxsize=4096)
def spelling_units(text: str) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKD", text.casefold())
    return tuple(re.findall("[a-z]+", "".join(ch for ch in text if not unicodedata.combining(ch))))


def changed_spellings(original: str, updated: str) -> tuple[str, ...]:
    """Lexical substitutions only. Ignore pure insertions, deletions and punctuation."""
    a, b = spelling_units(original), spelling_units(updated)
    edits = set()
    for tag, i, j, start, end in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "replace":
            edits.update(w for w in b[start:end] if len(w) >= 4 and w not in a[i:j])
    return tuple(sorted(edits))


def adjusted_costs(texts, costs, forms, weight):
    """All paths matching a changed spelling get identical credit, once per form per segment."""
    if not math.isfinite(weight) or weight < 0 or len(texts) != len(costs):
        raise ValueError("Invalid lexical score inputs")
    if not weight or not forms:
        return list(costs)
    if len(texts) != 5:
        raise ValueError("Expected four ASR streams and one frozen post-edit")
    # Credit is local to the fifth path's aligned time span. A mention elsewhere cannot win.
    here = set(forms).intersection(spelling_units(texts[-1]))
    return [c - weight * len(here.intersection(spelling_units(t))) for c, t in zip(costs, texts, strict=True)]


def choose_segment(texts, reads, costs, forms, weight):
    """Apply the guard6 experiment's cost, acoustic, text tie break."""
    values = adjusted_costs(texts, costs, forms, weight)
    if len(texts) != 5 or len(texts) != len(reads):
        raise ValueError("Expected five aligned candidates")
    if not all(math.isfinite(v) for v in (*values, *reads)):
        raise ValueError("Non-finite score")
    return min(range(5), key=lambda i: (values[i], reads[i], texts[i]))


def replay(record, weight):
    """Reference-free replay of precomputed REFLECT costs."""
    forms = changed_spellings(record["original"], record["edited"])
    path = []
    result = []
    for part in record["segments"]:
        k = choose_segment(part["texts"], part["reads"], part["costs"], forms, weight)
        path.append(k)
        if part["texts"][k]:
            result.append(part["texts"][k])
    return dict(id=record["id"], path=path, text=" ".join(result))


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="Replay five frozen paths from a JSONL stream on stdin.")
    parser.add_argument("--spelling-weight", type=float, default=0.0)
    args = parser.parse_args()
    for line in sys.stdin:
        print(json.dumps(replay(json.loads(line), args.spelling_weight), ensure_ascii=False))
