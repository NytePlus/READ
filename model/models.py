from abc import ABC, abstractmethod

from torch import Tensor, nn
from torch.distributions import Distribution


class ASRModel(nn.Module, ABC):
    @abstractmethod
    def asr(self, audio: Tensor, *, sample_rate: int, n_best: int = 1) -> list[str]:
        """Return up to n_best transcriptions in the decoder's rank order."""
        raise NotImplementedError


class AudioGivenText(Distribution, ABC):
    """Conditional distribution over mono audio waveforms given a transcription."""

    arg_constraints = {}

    @abstractmethod
    def log_prob(self, value: Tensor, *, text: str, sample_rate: int) -> Tensor:
        """Return the scalar log likelihood of the whole observed waveform."""
        raise NotImplementedError


class TextGivenAudio:
    """Compose an acoustic likelihood and a text prior using Bayes' rule."""

    def __init__(
        self,
        audio_given_text: AudioGivenText,
        text_prior: Distribution,
        audio_prior: Distribution | None = None,
    ):
        self.audio_given_text = audio_given_text
        self.text_prior = text_prior
        self.audio_prior = audio_prior

    def log_prob(self, value: str, *, audio: Tensor, sample_rate: int) -> Tensor:
        """Return log p(text | audio), or log p(audio, text) if evidence is absent."""
        log_likelihood = self.audio_given_text.log_prob(
            audio, text=value, sample_rate=sample_rate
        )
        log_joint = log_likelihood + self.text_prior.log_prob(value)
        if self.audio_prior is None:
            return log_joint

        return log_joint - self.audio_prior.log_prob(audio)
