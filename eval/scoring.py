"""READ and context-aware REFLECT scores."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from eval.kl_reflect import Solution, solve
from eval.segments import monotonic_path
from model.audio import Audio
from model.probability.cosyvoice import CosyVoice2AudioGivenText
from model.probability.models import TextPrior
from model.probability.qwen import Qwen2BaseTextPrior, Qwen3BaseTextPrior, TextTokenScore


class READScore:
    """READ(x, y) = -sum_t log p(y_t | y_<t, x), without EOS."""

    def __init__(self, model: CosyVoice2AudioGivenText):
        self.model = model

    def frame_scores(
        self, audio: Audio, *, text: str, align: bool = False
    ) -> tuple[Tensor, Tensor | None, list[str]]:
        """Frame NLL without EOS, optional attention, and text pieces."""
        log_probs, attention, pieces = self.model.log_probs_with_alignment(
            audio, text=text, align=align
        )
        return -log_probs[:-1], attention, pieces

    def score(self, audio: Audio, *, text: str) -> Tensor:
        frames, _, _ = self.frame_scores(audio, text=text)
        return frames.sum()


def _token_nll_on_frames(
    text: str,
    pieces: list[str],
    attention: Tensor,
    token_scores: list[TextTokenScore],
) -> Tensor:
    """Preserve LM NLL while moving Qwen text tokens onto acoustic frames."""
    frames, columns = attention.shape
    if columns != len(pieces) or "".join(pieces) != text:
        raise ValueError("Attention pieces must reconstruct the scored text")
    result = torch.zeros(frames, dtype=torch.float32)
    if not token_scores:
        return result

    boundaries = np.cumsum([0, *(len(piece) for piece in pieces)])
    column_nll = np.zeros(columns, dtype=np.float64)
    for token in token_scores:
        if not 0 <= token.start <= token.end <= len(text):
            raise ValueError("Qwen token offset is outside the text")
        overlaps = np.maximum(
            0,
            np.minimum(boundaries[1:], token.end)
            - np.maximum(boundaries[:-1], token.start),
        )
        if overlaps.sum() == 0:
            column = min(
                max(int(np.searchsorted(boundaries, token.start, side="right") - 1), 0),
                columns - 1,
            )
            overlaps[column] = 1
        column_nll += -token.log_prob * overlaps / overlaps.sum()

    if frames == 1:
        path = np.zeros(1, dtype=np.int32)
    else:
        path = monotonic_path(attention.detach().float().cpu().numpy())
    for column, value in enumerate(column_nll):
        assigned = np.flatnonzero(path == column)
        if len(assigned) == 0:
            assigned = np.array([
                min(int(np.searchsorted(path, column)), frames - 1)
            ])
        result[torch.as_tensor(assigned)] += float(value) / len(assigned)
    expected = -sum(token.log_prob for token in token_scores)
    if not torch.isclose(result.sum(), result.new_tensor(expected), rtol=1e-5, atol=1e-5):
        raise RuntimeError("Text-to-frame alignment did not preserve LM NLL")
    return result


class REFLECTScore:
    """Score aligned frames or rank cached candidates without loading both models.

    Acoustic extraction requires audio_given_text. LM extraction requires text_prior.
    Candidate selection uses cached NLLs. The caller supplies the context,
    candidate set, reference-free base index and the desired LM token span.
    """

    def __init__(
        self,
        audio_given_text: READScore | None = None,
        text_prior: Qwen2BaseTextPrior | Qwen3BaseTextPrior | None = None,
        *,
        lambda_: float = 1.0,
    ):
        if not np.isfinite(lambda_) or lambda_ < 0:
            raise ValueError("lambda must be finite and nonnegative")
        self.audio_given_text = audio_given_text
        self.text_prior = text_prior
        self.lambda_ = float(lambda_)

    def acoustic_frames(self, audio: Audio, *, text: str) -> tuple[Tensor, Tensor, list[str]]:
        """Return aligned READ NLLs, attention and text pieces, excluding speech EOS."""
        if self.audio_given_text is None:
            raise RuntimeError("Acoustic scoring requires a READ backend")
        acoustic, attention, pieces = self.audio_given_text.frame_scores(
            audio, text=text, align=True
        )
        if attention is None:
            raise RuntimeError("READ backend did not return alignment")
        return acoustic, attention, pieces

    def token_nll(self, text: str, *, context: str) -> Tensor:
        """Score only the candidate tokens. Context and EOS are never targets."""
        if self.text_prior is None:
            raise RuntimeError("Language scoring requires a text prior")
        if not text:
            return torch.empty(0)
        return -self.text_prior.log_probs(text, context=context, include_eos=False)

    def segment_nll(
        self, text: str, *, context: str, start: int, end: int
    ) -> dict[str, float | int]:
        """Summarize one forward pass over the full draft using token offsets [start, end)."""
        values = self.token_nll(text, context=context).tolist()
        start = min(start, len(values))
        end = max(start, min(end, len(values)))
        result = {}
        for scope, span in (
            ("full", values), ("from_seg", values[start:]), ("seg", values[start:end])
        ):
            result[f"nll_{scope}"] = float(sum(span))
            result[f"len_{scope}"] = max(1, len(span))
        return result

    def components(
        self, audio: Audio, *, text: str, context: str
    ) -> tuple[Tensor, Tensor, Tensor, list[str]]:
        acoustic, attention, pieces = self.acoustic_frames(audio, text=text)
        if self.text_prior is None:
            raise RuntimeError("Frame alignment requires a text prior")
        tokens = self.text_prior.token_scores(text, context=context)
        language = _token_nll_on_frames(text, pieces, attention, tokens)
        return acoustic, language, attention, pieces

    def combine(self, acoustic, language):
        """Linear fusion for either frame tensors or scalar candidate NLLs."""
        return acoustic + self.lambda_ * language

    def kl_posterior(self, reads, language, log_asr, *, budget: float) -> Solution:
        """Tilt ASR scores toward REFLECT for a batch of equal-size N-best lists.

        All three arrays have shape (utterances, candidates). The budget in
        nats applies to every row. Use probabilities.argmax(1) for decoding.
        """
        acoustic, lm = np.asarray(reads, dtype=float), np.asarray(language, dtype=float)
        if acoustic.shape != lm.shape:
            raise ValueError("Expected one language score per acoustic score")
        return solve(log_asr, self.combine(acoustic, lm), budget)

    @staticmethod
    def gate(
        reads: Sequence[float], base_idx: int, gamma: float, tau: float
    ) -> list[int]:
        """Return admitted indices in input order, always retaining the base."""
        if not 0 <= base_idx < len(reads):
            raise ValueError("Expected a valid base index")
        threshold = (1.0 - gamma) * reads[base_idx] * (1.0 + tau)
        return [
            i for i, read in enumerate(reads)
            if i == base_idx or read <= threshold
        ]

    def select(
        self,
        reads: Sequence[float],
        language: Sequence[float],
        *,
        lengths: Sequence[int] | None = None,
        alpha: float = 0.0,
        mode: Literal["bayesian", "gated", "gated-bayesian"] = "bayesian",
        base_idx: int = 0,
        gamma: float = 0.0,
        tau: float = 0.0,
    ) -> int:
        """Return the winning index. Ties prefer the base, then input order.

        Bayesian ranks all candidates by fused NLL. Both gated modes retain
        the base and apply the acoustic threshold to other candidates. Gated
        ranks survivors by LM alone. Gated Bayesian uses unadjusted READ in
        fusion, so the base discount affects admission only.
        """
        size = len(reads)
        if not 0 <= base_idx < size or len(language) != size:
            raise ValueError("Expected matching candidate scores and a valid base index")
        if (lengths is None and alpha != 0) or (lengths is not None and len(lengths) != size):
            raise ValueError("Length scaling requires one token count per candidate")
        if mode not in ("bayesian", "gated", "gated-bayesian"):
            raise ValueError(f"Unknown REFLECT mode: {mode}")

        candidates = (
            range(size) if mode == "bayesian"
            else self.gate(reads, base_idx, gamma, tau)
        )

        def cost(i: int) -> float:
            lm = language[i]
            if alpha:
                lm = TextPrior.normalize_nll(lm, lengths[i], alpha)
            return lm if mode == "gated" else self.combine(reads[i], lm)

        return min(candidates, key=lambda i: (cost(i), i != base_idx))

    def frame_scores(
        self, audio: Audio, *, text: str, context: str
    ) -> Tensor:
        acoustic, language, _, _ = self.components(
            audio, text=text, context=context
        )
        return self.combine(acoustic, language)

    def score(self, audio: Audio, *, text: str, context: str) -> Tensor:
        return self.frame_scores(audio, text=text, context=context).sum()
