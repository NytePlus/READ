"""Backend interfaces."""

from abc import ABC, abstractmethod

import torch
from torch import nn

from model.audio import Audio


class ASRModel(nn.Module, ABC):
    @abstractmethod
    def asr(self, audio: Audio, *, n_best: int = 1) -> list[str]:
        """Return up to n_best transcriptions in decoder rank order."""
        ...

    @torch.inference_mode()
    def asr_batch(self, audios: list[Audio], *, n_best: int = 1) -> list[list[str]]:
        """Transcribe a batch of Audio objects; backends may override for batching."""
        return [self.asr(audio, n_best=n_best) for audio in audios]
