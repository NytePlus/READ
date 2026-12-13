"""Whisper distributions: p(x | y) and p(x_i | x_<i, y)."""

from weakref import ref

import torch
from torch import Tensor

from model.audio import Audio, audio_16k
from model.backends.whisper import WhisperASR
from model.probability.models import NextTokenGivenAudio, TextGivenAudio


class WhisperNextTokenGivenAudio(NextTokenGivenAudio):
    """p(x_i | x_<i, y), with Whisper's fixed transcription prompt."""

    def __init__(self, asr: WhisperASR):
        from whisper.tokenizer import get_tokenizer

        if asr.model.is_multilingual and asr.language is None:
            raise ValueError('Set an explicit Whisper language for probability scoring')
        self.model = asr.model
        self.tokenizer = get_tokenizer(
            self.model.is_multilingual, num_languages=self.model.num_languages,
            language=asr.language, task='transcribe',
        )
        self.prompt = self.tokenizer.sot_sequence_including_notimestamps
        self.eos_id = self.tokenizer.eot
        self._cached_audio = None

    def _audio_features(self, audio: Audio) -> Tensor:
        from whisper.audio import N_SAMPLES, log_mel_spectrogram, pad_or_trim

        waveform = audio.waveform
        version = None if waveform.is_inference() else waveform._version
        if self._cached_audio is not None:
            previous, rate, previous_version, features = self._cached_audio
            if version is not None and previous() is waveform and rate == audio.sample_rate and version == previous_version:
                return features
        resampled = audio_16k(audio)
        if resampled.numel() > N_SAMPLES:
            raise ValueError('Whisper probability scoring supports at most 30 seconds; split audio explicitly')
        mel = log_mel_spectrogram(pad_or_trim(resampled), n_mels=self.model.dims.n_mels)
        parameter = next(self.model.parameters())
        features = self.model.embed_audio(mel.to(device=parameter.device, dtype=parameter.dtype).unsqueeze(0))
        self._cached_audio = (ref(waveform), audio.sample_rate, version, features)
        return features

    def _logits(self, text_prefix: Tensor, audio: Audio) -> Tensor:
        if text_prefix.ndim != 1 or (text_prefix.numel() and text_prefix.dtype not in (torch.int32, torch.int64)):
            raise ValueError('Expected 1-D integer text IDs')
        if torch.any((text_prefix < 0) | (text_prefix >= self.model.dims.n_vocab)):
            raise ValueError('Text ID is outside the Whisper vocabulary')
        if torch.any(text_prefix == self.eos_id):
            raise ValueError('Text history must not contain EOT')
        if len(self.prompt) + len(text_prefix) > self.model.dims.n_text_ctx:
            raise ValueError('Text exceeds Whisper decoder context')
        features = self._audio_features(audio)
        prefix = text_prefix.to(device=features.device, dtype=torch.long)
        inputs = torch.cat((prefix.new_tensor(self.prompt), prefix)).unsqueeze(0)
        return self.model.logits(inputs, features).float()

    @torch.inference_mode()
    def log_prob(self, value: int, *, text_prefix: Tensor, audio: Audio) -> Tensor:
        """log p(x_i | x_<i, y); EOT is a valid next observation."""
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < self.model.dims.n_vocab:
            raise ValueError('Expected a Whisper vocabulary ID')
        logits = self._logits(text_prefix, audio)[0, -1]
        return logits.log_softmax(dim=-1)[value].cpu()


class WhisperTextGivenAudio(TextGivenAudio):
    """p(x | y) = product_i p(x_i | x_<i, y), including EOT."""

    def __init__(self, next_token: WhisperNextTokenGivenAudio):
        self.next_token = next_token

    def log_prob(self, text: str, *, audio: Audio) -> Tensor:
        """log p(x | y)"""
        return self.log_probs(text, audio=audio).sum()

    @torch.inference_mode()
    def log_probs(self, text: str, *, audio: Audio) -> Tensor:
        """One term per text ID, followed by EOT; the prompt is not scored."""
        step = self.next_token
        ids = torch.tensor(step.tokenizer.encode(text), dtype=torch.long)
        logits = step._logits(ids, audio)[0, len(step.prompt) - 1:]
        targets = torch.cat((ids, ids.new_tensor([step.eos_id]))).to(logits.device)
        return logits.log_softmax(dim=-1).gather(-1, targets[:, None]).squeeze(-1).cpu()
