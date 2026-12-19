"""x: text; y: audio. log_prob returns a scalar natural logarithm."""

from abc import ABC, abstractmethod

from torch import Tensor

from model.audio import Audio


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

    @staticmethod
    def normalize_nll(nll: float, length: int, alpha: float) -> float:
        """Scale a cached text NLL by token count without loading the model."""
        return nll / max(1, length) ** alpha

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
