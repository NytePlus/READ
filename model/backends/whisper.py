"""Whisper transcription and native beam search."""

import re
import unicodedata
from pathlib import Path
from types import MethodType

import torch
from torch import Tensor

from model.audio import Audio, audio_16k
from model.backends.models import ASRModel


def _candidate_key(text: str) -> str:
    text = re.sub(r"<\|\d+(?:\.\d+)?\|>", "", text)
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(char for char in text if not unicodedata.category(char).startswith("P"))
    return " ".join(text.split())


def _unique_ranked(candidates: list[tuple[float, str]], count: int) -> list[tuple[float, str]]:
    unique = []
    seen = set()
    for score, text in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
        key = _candidate_key(text)
        if key in seen:
            continue
        unique.append((score, text))
        seen.add(key)
        if len(unique) == count:
            break
    return unique


def _update_whisper_beams(
    decoder, tokens: Tensor, logits: Tensor, sum_logprobs: Tensor
) -> tuple[Tensor, bool]:
    """Apply Whisper v20250625 beam selection with batched device transfers."""
    beam_size = decoder.beam_size
    if tokens.shape[0] % beam_size:
        raise ValueError("The number of hypotheses must be a multiple of the beam size")
    n_audio = tokens.shape[0] // beam_size
    if decoder.finished_sequences is None:
        decoder.finished_sequences = [{} for _ in range(n_audio)]

    logprobs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
    beam_logprobs, beam_tokens = logprobs.topk(beam_size + 1, dim=-1)
    beam_scores = (sum_logprobs[:, None] + beam_logprobs).tolist()
    beam_tokens = beam_tokens.tolist()
    prefixes = tokens.tolist()

    next_tokens, next_scores, source_indices = [], [], []
    for audio_index in range(n_audio):
        scores, sources, finished = {}, {}, {}
        first_beam = audio_index * beam_size
        for source_index in range(first_beam, first_beam + beam_size):
            prefix = tuple(prefixes[source_index])
            for score, token in zip(beam_scores[source_index], beam_tokens[source_index], strict=True):
                sequence = (*prefix, token)
                scores[sequence] = score
                sources[sequence] = source_index

        saved = 0
        for sequence in sorted(scores, key=scores.get, reverse=True):
            if sequence[-1] == decoder.eot:
                finished[sequence] = scores[sequence]
                continue
            next_tokens.append(sequence)
            next_scores.append(scores[sequence])
            source_indices.append(sources[sequence])
            saved += 1
            if saved == beam_size:
                break

        previously_finished = decoder.finished_sequences[audio_index]
        for sequence in sorted(finished, key=finished.get, reverse=True):
            if len(previously_finished) >= decoder.max_candidates:
                break
            previously_finished[sequence] = finished[sequence]

    sum_logprobs[:len(next_scores)].copy_(sum_logprobs.new_tensor(next_scores))
    decoder.inference.rearrange_kv_cache(source_indices)
    complete = all(
        len(sequences) >= decoder.max_candidates for sequences in decoder.finished_sequences
    )
    return tokens.new_tensor(next_tokens), complete


class WhisperASR(ASRModel):
    """Whisper transcription and ranked alternatives from its native beam search."""

    def __init__(
        self,
        model_name: str = "large-v3",
        *,
        device: str = "cuda",
        language: str | None = None,
        initial_prompt: str | None = None,
        beam_size: int = 60,
        top1_beam_size: int | None = None,
        download_root: str | Path | None = None,
    ):
        super().__init__()
        import whisper
        from whisper.model import LayerNorm

        if beam_size < 1 or (top1_beam_size is not None and top1_beam_size < 1):
            raise ValueError("Whisper beam sizes must be positive")
        self.language = language
        self.initial_prompt = initial_prompt
        self.beam_size = beam_size
        self.top1_beam_size = top1_beam_size
        self.fp16 = torch.device(device).type == "cuda"
        self.model = whisper.load_model(model_name, device="cpu", download_root=download_root)
        if self.fp16:
            self.model.half()
            for layer in self.model.modules():
                if isinstance(layer, LayerNorm):
                    layer.float()
        self.model.to(device).eval()

    @torch.inference_mode()
    def asr(self, audio: Audio, *, n_best: int = 1) -> list[str]:
        from whisper.audio import N_SAMPLES

        if not 1 <= n_best <= self.beam_size:
            raise ValueError("n_best must be between one and the Whisper beam size")
        waveform = audio_16k(audio)
        if n_best == 1:
            result = self.model.transcribe(
                waveform,
                language=self.language,
                initial_prompt=self.initial_prompt,
                task="transcribe",
                fp16=self.fp16,
                beam_size=self.top1_beam_size,
                verbose=None,
            )
            return [result["text"].strip()]

        # DecodingTask handles one 30 s Whisper encoder window. For longer
        # utterances, combine independently ranked windows by summed scores.
        candidates = [(0.0, "")]
        for chunk in waveform.split(N_SAMPLES):
            decoded = self._beam_candidates(chunk)
            combined = [
                (score + chunk_score, f"{prefix} {text}".strip())
                for score, prefix in candidates
                for chunk_score, text in decoded
            ]
            combined.sort(key=lambda candidate: candidate[0], reverse=True)
            candidates = combined[: self.beam_size]
        return [text for _, text in candidates[:n_best]]

    def _beam_candidates(self, waveform: Tensor) -> list[tuple[float, str]]:
        from whisper import DecodingOptions, log_mel_spectrogram, pad_or_trim
        from whisper.decoding import DecodingTask

        mel = log_mel_spectrogram(pad_or_trim(waveform), n_mels=self.model.dims.n_mels)
        mel = mel.to(self.model.device)
        options = DecodingOptions(
            language=self.language,
            prompt=self.initial_prompt,
            task="transcribe",
            fp16=self.fp16,
            temperature=0.0,
            beam_size=self.beam_size,
            without_timestamps=True,
        )
        task = DecodingTask(self.model, options)
        task.decoder.update = MethodType(_update_whisper_beams, task.decoder)
        ranker = task.sequence_ranker
        candidates = []

        class CaptureCandidateRanking:
            def rank(self, groups, group_scores):
                tokens, scores = groups[0], group_scores[0]
                candidates.extend(
                    (
                        float(logprob) / max(1, len(sequence)),
                        task.tokenizer.decode(sequence.tolist()).strip(),
                    )
                    for sequence, logprob in zip(tokens, scores, strict=True)
                )
                return ranker.rank(groups, group_scores)

        def share_audio_features(module, args):
            query, encoder_features = args
            return query, encoder_features[:1]

        # Only one utterance enters this task. All beams share encoder features,
        # so cache one set of cross-attention keys and values and broadcast it.
        task.sequence_ranker = CaptureCandidateRanking()
        hooks = [
            block.cross_attn.register_forward_pre_hook(share_audio_features)
            for block in self.model.decoder.blocks
        ]
        try:
            task.run(mel.unsqueeze(0))
        finally:
            for hook in hooks:
                hook.remove()
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        return candidates[: self.beam_size]
