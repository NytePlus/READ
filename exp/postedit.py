"""Generate one optional Table 2 stream. This is the only stage that calls the API."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
from collections import Counter
from dataclasses import replace
from pathlib import Path

from eval.postedit import parse
from exp.postedit_context import DEFAULT_WINDOW, WINDOWS, contexts
from model.backends.grounded_postedit import GroundedPostEditor
from model.backends.llm_postedit import KEY_ENV, DeepSeekPostEditor, PostEditError


def hypotheses(path: Path) -> dict[str, str]:
    """Project only ID and four-way hypothesis. Reject ambiguous input files."""
    data = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict) or row.keys() != {"id", "hyp"}:
                raise ValueError("Expected exactly id and hyp in each input row")
            uid, hyp = row["id"], row["hyp"]
            if not isinstance(uid, str) or not uid or uid in data or not isinstance(hyp, str):
                raise ValueError("Missing or duplicate ID or invalid hypothesis")
            if len(hyp.splitlines()) > 1 or len(hyp) > 16384:
                raise ValueError("Expected a single line of speech per hypothesis")
            data[uid] = hyp
    if not data:
        raise ValueError("No input hypotheses")
    return data


def candidate(editor, dataset: str, uid: str, hyp: str, language: str, raw: dict | None):
    """Package one live or previously cached response for the two Table 2 entry points."""
    if raw is not None:
        text, reason = parse(hyp, raw, language)
        metadata = {
            k: raw[k]
            for k in (
                "finish",
                "requested_model",
                "provider_model",
                "input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "requests",
                "searches",
                "failed_searches",
                "results",
                "search_provider",
                "lookup_status",
                "verified_count",
                "verification_model",
                "verification_status",
                "public_books",
                "edition_queries",
                "edition_used",
                "number_checked",
                "number_accepted",
                "public_prior",
                "chapter",
            )
            if k in raw
        }
    else:
        text, reason = hyp, "empty"
        metadata = {"requests": 0, "searches": 0, "failed_searches": 0}
    if getattr(editor, "save_chapter_sources", False):
        metadata.setdefault("chapter", dict(books=[], stems=[]))
    if getattr(editor, "edition_retry", False):
        metadata["edition_retry"] = True
    if getattr(editor, "distinct_excerpts", False):
        metadata["distinct_excerpts"] = True
    if getattr(editor, "save_public_prior", False):
        metadata.setdefault("public_prior", "")
        metadata.setdefault("search_provider", editor.provider_id)
    return dict(
        dataset=dataset,
        id=uid,
        texts=[text],
        reason=reason,
        request_sha256=editor.fingerprint(hyp),
        language=language,
        web=editor.web,
        **metadata,
    )


def generate(
    editor,
    src: Path,
    directory: Path,
    dataset: str,
    language: str,
    *,
    prior: Path | None = None,
    window: str | None = None,
):
    """Append completed rows under a lock. Publish only a complete, matching file."""
    if not dataset or Path(dataset).name != dataset or dataset in {".", ".."}:
        raise ValueError("Invalid dataset name")
    data = hypotheses(src)
    if window is not None and prior is None:
        raise ValueError("A context window requires a prior transcript file")
    histories = (
        contexts(dataset, data, prior, DEFAULT_WINDOW if window is None else window)
        if prior is not None
        else None
    )

    def for_row(uid):
        return replace(editor, history=histories[uid][1]) if histories is not None else editor

    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{dataset}.jsonl"
    partial = dest.with_suffix(".partial")
    counts = Counter()
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = dest.exists()
        sources = {src.resolve()}
        if prior is not None:
            sources.add(prior.resolve())
        if dest.resolve() in sources or partial.resolve() in sources:
            raise ValueError("Use a separate output directory")
        seen = set()
        with (dest if complete else partial).open("rb" if complete else "a+b") as stream:
            stream.seek(0)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    raise ValueError("Incomplete cached row. Inspect the partial file before retrying.")
                row = json.loads(line)
                uid = row["id"]
                if (
                    uid in seen
                    or uid not in data
                    or row["dataset"] != dataset
                    or row["language"] != language
                    or row["request_sha256"] != for_row(uid).fingerprint(data[uid])
                ):
                    raise ValueError("Stale or duplicate post-edit. Use a fresh output directory.")
                seen.add(uid)
                counts["cached"] += 1
            if complete and seen != data.keys():
                raise ValueError("Input set changed. Use a fresh output directory.")
            for uid, hyp in data.items():
                if uid in seen:
                    continue
                active = for_row(uid)
                raw = active.generate(hyp) if hyp.strip() else None
                row = candidate(active, dataset, uid, hyp, language, raw)
                stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())
                counts.update([row["reason"]])
                counts["searches"] += row["searches"]
                counts["failed_searches"] += row["failed_searches"]
        if not complete:
            partial.replace(dest)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL with id and hyp only")
    parser.add_argument(
        "--prior-transcripts",
        type=Path,
        help="Disjoint prior-only JSONL with id and text, grouped by chapter or call",
    )
    parser.add_argument(
        "--context-window", choices=WINDOWS, help=f"With prior transcripts, {DEFAULT_WINDOW} by default"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--language", choices=("en", "zh-en"), required=True)
    parser.add_argument(
        "--thinking",
        choices=("disabled", "default"),
        default="disabled",
        help="default leaves reasoning to the gateway. Web search requires disabled.",
    )
    parser.add_argument("--key-env", default=KEY_ENV, help="Name of the AISpeech key environment variable")
    parser.add_argument(
        "--web",
        choices=("off", "auto", "verify", "check", "public"),
        default="off",
        help="auto checks recent terms, verify checks public names, check requests a lookup per input, public uses DDGS and book excerpts (public English only)",
    )
    parser.add_argument(
        "--save-public-prior",
        action="store_true",
        help="With --web public only. Keep filtered titles and snippets for a shared LM context.",
    )
    parser.add_argument(
        "--distinct-excerpts",
        action="store_true",
        help="Drop snippets with even a three-of-four aligned match against the input or draft",
    )
    parser.add_argument(
        "--edition-retry",
        action="store_true",
        help="For public inputs without a verified book link, search an edition by the validated query or its first name",
    )
    parser.add_argument(
        "--save-chapter-sources",
        action="store_true",
        help="Keep canonical public book IDs and cue prefixes for causal offline Bayes scoring",
    )
    args = parser.parse_args()
    if args.save_chapter_sources and not args.save_public_prior:
        parser.error("--save-chapter-sources requires --save-public-prior")
    if args.edition_retry and args.web != "public":
        parser.error("--edition-retry requires --web public")
    if args.distinct_excerpts and args.web != "public":
        parser.error("--distinct-excerpts requires --web public")
    if args.save_public_prior and args.web != "public":
        parser.error("--save-public-prior requires --web public")
    os.umask(0o077)
    os.environ.pop("SSLKEYLOGFILE", None)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if args.web != "off" and args.thinking != "disabled":
        parser.error("Web lookup requires --thinking disabled")
    if args.context_window and args.prior_transcripts is None:
        parser.error("--context-window requires --prior-transcripts")
    if args.web == "public":
        if args.language != "en":
            parser.error("Public phrase searches require public English audio")
        editor = GroundedPostEditor(
            key_env=args.key_env,
            save_public_prior=args.save_public_prior,
            save_chapter_sources=args.save_chapter_sources,
            distinct_excerpts=args.distinct_excerpts,
            edition_retry=args.edition_retry,
        )
    else:
        editor = DeepSeekPostEditor(web=args.web, key_env=args.key_env, thinking=args.thinking)
    try:
        print(
            generate(
                editor,
                args.input,
                args.out_dir,
                args.dataset,
                args.language,
                prior=args.prior_transcripts,
                window=args.context_window,
            )
        )
    except PostEditError as exc:
        parser.exit(1, f"{exc}. Completed rows are preserved.\n")


if __name__ == "__main__":
    main()
