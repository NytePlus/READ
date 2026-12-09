"""READ uses observed-frame NLL, excluding the termination event."""

from typing import Protocol

from torch import Tensor

from model.models import Audio


class FrameScorer(Protocol):
    def frame_scores(
        self, audio: Audio, *, text: str, align: bool = False
    ) -> tuple[Tensor, Tensor | None, list[str]]:
        ...


class READScore:
    """READ(x, y) = -sum_t log p(y_t | y_<t, x), without EOS."""

    def __init__(self, model: FrameScorer):
        self.model = model

    def score(self, audio: Audio, *, text: str) -> Tensor:
        frames, _, _ = self.model.frame_scores(audio, text=text)
        return frames.sum()
