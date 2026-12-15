"""Audio observations and shared waveform preparation."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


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


def audio_16k(value: Audio) -> Tensor:
    audio, sample_rate = value.waveform, value.sample_rate
    if audio.ndim != 1 or not audio.numel() or sample_rate <= 0:
        raise ValueError("Expected nonempty mono audio and a positive sample rate")
    audio = audio.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if sample_rate == 16000:
        return audio
    from scipy.signal import resample_poly

    divisor = math.gcd(16000, sample_rate)
    waveform = resample_poly(audio.numpy(), 16000 // divisor, sample_rate // divisor)
    return torch.from_numpy(waveform)
