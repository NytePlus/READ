from torch import Tensor

from model.models import AudioGivenText


class READScore:
    """Compute the utterance-level acoustic discrepancy from a TTS likelihood."""

    def __init__(self, audio_given_text: AudioGivenText):
        self.audio_given_text = audio_given_text

    def score(self, audio: Tensor, *, text: str, sample_rate: int) -> Tensor:
        """Return the negative log likelihood of the audio given the text."""
        return -self.audio_given_text.log_prob(
            audio, text=text, sample_rate=sample_rate
        )
