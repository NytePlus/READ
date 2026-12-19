"""Speech-to-text attention alignment and READ segment combination."""

import re
from dataclasses import dataclass

import numpy as np
from torch import Tensor

from utils import normalizer


@dataclass(frozen=True)
class WordSpan:
    start: int
    end: int
    word: str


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


def word_spans(pieces: list[str], attention: Tensor) -> list[WordSpan]:
    if attention.shape[1] != len(pieces):
        raise ValueError("Attention columns must match the decoded text pieces")
    if not pieces:
        return []
    if attention.shape[0] == 1:
        return [WordSpan(0, 1, word) for word in "".join(pieces).split()]
    path = monotonic_path(attention.detach().float().cpu().numpy())
    offsets = np.cumsum([0, *(len(piece) for piece in pieces)])
    spans = []
    for match in re.finditer(r"\S+", "".join(pieces)):
        start_token = max(0, np.searchsorted(offsets, match.start(), side="right") - 1)
        end_token = np.searchsorted(offsets, match.end(), side="left")
        start_frame = int(path.searchsorted(start_token))
        end_frame = int(path.searchsorted(end_token))
        # Preserve words whose text tokens the monotone path skips.
        start_frame = min(start_frame, len(path) - 1)
        spans.append(WordSpan(start_frame, max(start_frame, end_frame), match.group()))
    return spans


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
            " ".join(span.word for span in spans if start <= span.start < end)
            for _, spans in candidates
        ]
        segments.append(AlignedSegment(start=int(start), end=int(end), reads=reads, texts=texts))
    return segments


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
    return " ".join(output)
