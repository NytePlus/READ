"""Reference-free post-edit validation and optional Table 2 candidate loading."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from eval.wer import words

LABEL = re.compile(r"^(?:corrected (?:current(?: line)?|transcript|text|version)|current)\s*:\s*", re.I)
WRAPPER = re.compile(
    r"^(?:here(?:'s| is| are) (?:the |your )?(?:corrected|revised|transcript)|"
    r"early transcript|earlier \(may contain errors\)|as an ai\b|note\s*:|\x60{3})",
    re.I,
)


def parse(hyp: str, raw: dict, lang: str, normalize=words) -> tuple[str, str]:
    """Return a single transcript or abstain, never choose among model samples."""
    text = raw["generated"].strip()
    if raw["finish"] in ("search_failed", "content_filter"):
        return hyp, raw["finish"]
    if raw["finish"] != "stop":
        return hyp, "cutoff"
    if "\nCURRENT\n" in text:
        text = text.rsplit("\nCURRENT\n", 1)[1].strip()
    text = LABEL.sub("", text).strip()
    if not text:
        return hyp, "empty"
    if len(text.splitlines()) != 1 or WRAPPER.match(text):
        return hyp, "wrapper"
    if lang == "zh-en" and re.search(r"[\u4e00-\u9fff]", hyp) and not re.search(r"[\u4e00-\u9fff]", text):
        return hyp, "script"
    if raw.get("searches") and re.search(r"https?://|\[\d+\]|【[^】]*】", text) and text != hyp:
        return hyp, "wrapper"
    old, new = normalize(hyp, lang), normalize(text, lang)
    if not old or not new:
        return hyp, "empty"
    if old == new:
        return hyp, "same"
    if len(new) > max(len(old) * 2, len(old) + 5):
        return hyp, "overflow"
    return text, "edit"


def stage_name(stage: str, directory: Path | None, dataset: str) -> str:
    """Keep the original four-way caches and all five-way artifacts disjoint."""
    if directory is None:
        return stage
    path = directory / f"{dataset}.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"{stage}_llm_{digest[:20]}"


def load_candidates(directory: Path, dataset: str, sources: list[dict]) -> dict[str, dict]:
    """Require an exact match to the four-stream intersection, never silently drop IDs."""
    path = directory / f"{dataset}.jsonl"
    expected = set.intersection(*(set(s) for s in sources))
    candidates = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            uid = row["id"]
            texts = row.get("texts")
            if (
                not line.endswith("\n")
                or row.get("dataset") != dataset
                or uid in candidates
                or not isinstance(texts, list)
                or len(texts) != 1
                or not isinstance(texts[0], str)
            ):
                raise ValueError(f"Invalid or duplicate post-edit in {path}")
            candidates[uid] = row
    if not expected or candidates.keys() != expected:
        raise ValueError(
            f"Post-edit ID mismatch in {path}: {len(expected - candidates.keys())} missing, "
            f"{len(candidates.keys() - expected)} extra"
        )
    return candidates


def export_hypotheses(directory: Path, dataset: str, hyps: dict[str, str]):
    """Write only the first-pass transcript and ID, never references or options."""
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{dataset}.jsonl"
    with NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            for uid, hyp in sorted(hyps.items()):
                stream.write(json.dumps({"id": uid, "hyp": hyp}, ensure_ascii=False) + "\n")
            stream.flush()
            try:
                os.link(temp, dest)
            except FileExistsError:
                if temp.read_bytes() != dest.read_bytes():
                    raise ValueError(f"Different hypotheses already exist in {dest}") from None
        finally:
            temp.unlink(missing_ok=True)
