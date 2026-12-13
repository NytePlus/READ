"""READ and context-aware REFLECT scores."""

import numpy as np
import torch
from torch import Tensor

from eval.segments import monotonic_path
from model.audio import Audio
from model.probability.cosyvoice import CosyVoice2AudioGivenText
from model.probability.qwen import Qwen2BaseTextPrior, TextTokenScore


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
    """Frame-aligned READ(x,y) - lambda log p(x | C)."""

    def __init__(
        self,
        read: READScore,
        text_prior: Qwen2BaseTextPrior,
        *,
        lambda_: float,
    ):
        if not np.isfinite(lambda_) or lambda_ < 0:
            raise ValueError("lambda must be finite and nonnegative")
        self.read = read
        self.text_prior = text_prior
        self.lambda_ = float(lambda_)

    def components(
        self, audio: Audio, *, text: str, context: str
    ) -> tuple[Tensor, Tensor, Tensor, list[str]]:
        acoustic, attention, pieces = self.read.frame_scores(
            audio, text=text, align=True
        )
        if attention is None:
            raise RuntimeError("READ backend did not return alignment")
        tokens = self.text_prior.token_scores(text, context=context)
        language = _token_nll_on_frames(text, pieces, attention, tokens)
        return acoustic, language, attention, pieces

    def frame_scores(
        self, audio: Audio, *, text: str, context: str
    ) -> Tensor:
        acoustic, language, _, _ = self.components(
            audio, text=text, context=context
        )
        return acoustic + self.lambda_ * language

    def score(self, audio: Audio, *, text: str, context: str) -> Tensor:
        return self.frame_scores(audio, text=text, context=context).sum()
