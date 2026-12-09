"""x: text; y: audio. log_prob returns a scalar natural logarithm."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor, nn


@dataclass(frozen=True)
class Audio:
    """A mono waveform and its sampling rate."""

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
        """log p(x | y), including the end of x."""
        ...


class NextTokenGivenAudio(ABC):
    """p(x_i | x_<i, y)"""

    @abstractmethod
    def log_prob(self, value: int, *, text_prefix: Tensor, audio: Audio) -> Tensor:
        """log p(x_i | x_<i, y); x_<i is a 1-D sequence of text IDs."""
        ...


class TextPrior(ABC):
    """p(x)"""

    @abstractmethod
    def log_prob(self, text: str) -> Tensor:
        """log p(x), including the end of x."""
        ...


class NextTokenPrior(ABC):
    """p(x_i | x_<i)"""

    @abstractmethod
    def log_prob(self, value: int, *, text_prefix: Tensor) -> Tensor:
        """log p(x_i | x_<i); x_<i is a 1-D sequence of text IDs."""
        ...


class AudioGivenText(ABC):
    """p(y | x), on the backend's declared audio representation."""

    @abstractmethod
    def log_prob(self, audio: Audio, *, text: str) -> Tensor:
        """log p(y | x), including the end of y."""
        ...


class NextFrameGivenText(ABC):
    """p(y_t | y_<t, x_<=kN), where (k-1)M < t <= kM.

    N and M are text and audio chunk lengths. The caller supplies only
    the available text prefix. Text IDs and audio frames form sequences
    along dimension zero; a frame's representation is backend-specific.
    End markers are explicit observations, not implied by prefix length.
    """

    @abstractmethod
    def log_prob(
        self, value: Tensor, *, audio_prefix: Tensor, text_prefix: Tensor
    ) -> Tensor:
        """log p(y_t | y_<t, x_<=kN)"""
        ...
