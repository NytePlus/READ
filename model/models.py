"""x: text; y: audio. log_prob returns a scalar natural logarithm."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor, nn


@dataclass(frozen=True)
class Audio:
    waveform: Tensor
    sample_rate: int

    def __post_init__(self):
        if self.waveform.ndim != 1 or self.waveform.numel() == 0:
            raise ValueError("Expected a nonempty mono waveform")
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int) or self.sample_rate <= 0:
            raise ValueError("Expected a positive integer sample rate")


class ASRModel(nn.Module, ABC):
    @abstractmethod
    def asr(self, audio: Audio, *, n_best: int = 1) -> list[str]:
        """Return up to n_best transcriptions in decoder rank order."""
        ...


class TextGivenAudio(ABC):
    """p(x | y)"""

    @abstractmethod
    def log_prob(self, text: str, *, audio: Audio) -> Tensor:
        ...


class NextTokenGivenAudio(ABC):
    """p(x_i | x_<i, y)"""

    @abstractmethod
    def log_prob(self, value: int, *, text_prefix: Tensor, audio: Audio) -> Tensor:
        ...


class TextPrior(ABC):
    """p(x)"""

    @abstractmethod
    def log_prob(self, text: str) -> Tensor:
        ...


class NextTokenPrior(ABC):
    """p(x_i | x_<i)"""

    @abstractmethod
    def log_prob(self, value: int, *, text_prefix: Tensor) -> Tensor:
        ...


class AudioGivenText(ABC):
    """p(y | x)"""

    @abstractmethod
    def log_prob(self, audio: Audio, *, text: str) -> Tensor:
        ...


class NextFrameGivenText(ABC):
    """p(y_t | y_<t, x_<=kN), where (k-1)M < t <= kM."""

    @abstractmethod
    def log_prob(self, value: Tensor, *, audio_prefix: Tensor, text_prefix: Tensor) -> Tensor:
        ...
