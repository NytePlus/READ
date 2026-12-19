"""Speech-to-text attention alignment and READ segment combination."""

from dataclasses import dataclass, field

import numpy as np
from torch import Tensor

from utils import normalizer


@dataclass(frozen=True)
class WordSpan:
    start: int
    end: int
    word: str
    # Original separators and punctuation are for rendering, never for timing.
    surface: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class AlignedSegment:
    start: int
    end: int
    reads: list[float]
    texts: list[str]


def monotonic_path(attention: np.ndarray) -> np.ndarray:
    """Maximize the attention sum with fixed endpoints and monotone text indices."""
    frames, tokens = attention.shape
    if frames < 1 or tokens < 1 or (frames == 1 and tokens != 1):
        raise ValueError("No monotone alignment satisfies the endpoint constraints")
    scores = np.full(tokens, -np.inf, dtype=attention.dtype)
    scores[0] = attention[0, 0]
    indices = np.arange(tokens, dtype=np.int32)
    predecessors = np.empty((frames, tokens), dtype=np.int32)
    for frame in range(1, frames):
        prefix = np.maximum.accumulate(scores)
        starts = np.empty(tokens, dtype=bool)
        starts[0] = True
        starts[1:] = prefix[1:] > prefix[:-1]
        predecessors[frame] = np.maximum.accumulate(np.where(starts, indices, 0))
        scores = prefix + attention[frame]
    path = np.empty(frames, dtype=np.int32)
    path[-1] = tokens - 1
    for frame in range(frames - 1, 0, -1):
        path[frame - 1] = predecessors[frame, path[frame]]
    return path


def word_spans(
    pieces: list[str], attention: Tensor, *, language: str | None = None
) -> list[WordSpan]:
    """Map source units to half-open frame ranges on the monotone attention path."""
    if attention.shape[1] != len(pieces):
        raise ValueError("Attention columns must match the decoded text pieces")
    if not pieces:
        return []
    text = "".join(pieces)
    if language is None:
        language = "zh-en" if normalizer.contains_chinese(text) else "en"
    ranges = normalizer.alignment_ranges(text, language)
    frames = attention.shape[0]
    path = None if frames == 1 else monotonic_path(attention.detach().float().cpu().numpy())
    offsets = np.cumsum([0, *(len(piece) for piece in pieces)])
    spans = []
    for i, (start, end) in enumerate(ranges):
        # A piece may cover multiple Han characters. They share its frames.
        if path is None:
            first, stop = 0, 1
        else:
            left = offsets.searchsorted(start, side="right") - 1
            right = offsets.searchsorted(end, side="left")
            first, stop = map(int, path.searchsorted([left, right]))
            first = min(first, frames - 1)
        surface = None
        if language != "en":
            next_start = ranges[i + 1][0] if i + 1 < len(ranges) else len(text)
            surface = text[start if i else 0:next_start]
        spans.append(WordSpan(first, max(first, stop), text[start:end], surface))
    return spans


def _span_text(spans: list[WordSpan]) -> str:
    if spans and spans[0].surface is not None:
        return "".join(span.surface for span in spans).strip()
    return " ".join(span.word for span in spans)


def extract_segments(
    candidates: list[tuple[Tensor, list[WordSpan]]],
    *,
    language: str = "en",
) -> list[AlignedSegment]:
    """Partition the shared acoustic timeline into disputed spans + trailing consensus."""
    frames = len(candidates[0][0])
    if any(len(nll) != frames for nll, _ in candidates):
        raise ValueError("Candidates must be scored on a shared acoustic time axis")

    # Use WER/MER tokens for agreement only. Keep original spans for timing and output.
    keys = [
        {(span.start, span.end, tokens) for span in spans if (tokens := normalizer.wer(span.word, language))}
        for _, spans in candidates
    ]
    consensus = set.intersection(*keys)
    # A consensus word can form a boundary only if no candidate word straddles it.
    span_end_by_frame = np.zeros(frames + 1, dtype=np.int32)
    for _, spans in candidates:
        for span in spans:
            span_end_by_frame[span.start + 1] = max(
                span_end_by_frame[span.start + 1], span.end
            )
    straddles = np.maximum.accumulate(span_end_by_frame) > np.arange(frames + 1)
    # Consensus ends mark the start of a possible subsequent disputed interval.
    provisional = {0, frames}
    provisional.update(
        boundary for start, end, _ in consensus for boundary in (start, end)
        if not straddles[boundary]
    )
    cuts = [0]
    boundaries = sorted(provisional)
    saw_dispute = False
    preceding_consensus = False
    for start, end in zip(boundaries, boundaries[1:]):
        agreed = all(
            key in consensus
            for candidate in keys
            for key in candidate
            if start <= key[0] < end
        )
        if agreed:
            preceding_consensus = True
        else:
            if saw_dispute and preceding_consensus:
                cuts.append(start)
            saw_dispute = True
            preceding_consensus = False
    if cuts[-1] != frames:
        cuts.append(frames)

    segments = []
    for start, end in zip(cuts, cuts[1:]):
        reads = [float(nll[start:end].sum()) for nll, _ in candidates]
        texts = [
            _span_text([span for span in spans if start <= span.start < end])
            for _, spans in candidates
        ]
        segments.append(AlignedSegment(start=int(start), end=int(end), reads=reads, texts=texts))
    return segments


def join_segments(parts: list[str]) -> str:
    """Avoid inserting spaces between adjacent Han characters at segment cuts."""
    result = []
    for part in parts:
        if not part:
            continue
        if result and not (normalizer.contains_chinese(result[-1][-1]) and normalizer.contains_chinese(part[0])):
            result.append(" ")
        result.append(part)
    return "".join(result)


def combine_segments(
    candidates: list[tuple[Tensor, list[WordSpan]]],
    base_index: int,
    base_scale: float = 0.95,
    *,
    language: str = "en",
) -> str:
    """Select the lowest READ within each disagreement and its trailing consensus."""
    output = []
    for seg in extract_segments(candidates, language=language):
        selected = min(
            range(len(seg.reads)),
            key=lambda index: (
                seg.reads[index] * (base_scale if index == base_index else 1.0),
                index != base_index,
            ),
        )
        if seg.texts[selected]:
            output.append(seg.texts[selected])
    return join_segments(output)
