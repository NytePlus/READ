"""Backend interfaces."""

from abc import ABC, abstractmethod

from torch import nn

from model.audio import Audio


class ASRModel(nn.Module, ABC):
    @abstractmethod
    def asr(self, audio: Audio, *, n_best: int = 1) -> list[str]:
        """Return up to n_best transcriptions in decoder rank order."""
        ...
