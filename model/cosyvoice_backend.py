"""READ scoring with the official CosyVoice2 speech tokenizer and LLM."""

from pathlib import Path
from weakref import ref

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model.models import Audio, AudioGivenText
from model.text_normalize import (
    CosyVoiceTextFrontend,
    TextNormalizer,
    identity_normalizer,
)


class CosyVoice2AudioGivenText(AudioGivenText):
    """p(encode(y), EOS | x), using CosyVoice2 full-text conditioning.

    This is a distribution over speech IDs, not waveform samples.
    The unistream backend does not implement the streaming NextFrameGivenText.
    """

    def __init__(
        self,
        model_dir: str | Path = "weights/CosyVoice2-0.5B",
        *,
        device: str = "cuda",
        alignment_heads: tuple[tuple[int, int], ...] = (),
        text_frontend: bool = True,
        text_normalizer: TextNormalizer | None = None,
    ):
        import onnxruntime
        from cosyvoice.llm.llm import Qwen2LM
        from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
        from cosyvoice.utils.common import ras_sampling
        from transformers import Qwen2Config, Qwen2ForCausalLM

        self.device = torch.device(device)
        self.alignment_heads = tuple(alignment_heads)
        self.text_frontend = bool(text_frontend)
        self.text_normalizer: TextNormalizer = text_normalizer or identity_normalizer
        self._text_frontend = CosyVoiceTextFrontend() if self.text_frontend else None
        model_dir = Path(model_dir)
        qwen_dir = model_dir / "CosyVoice-BlankEN"
        config = Qwen2Config.from_pretrained(qwen_dir)
        config._attn_implementation = "eager"
        # Import the official Qwen2LM. Its checkpoint includes the Qwen backbone
        # under llm.model, so no separate base-model weights are needed.
        with torch.device("meta"):
            encoder = nn.ModuleDict({"model": Qwen2ForCausalLM(config)})
            self.llm = Qwen2LM(
                llm_input_size=config.hidden_size,
                llm_output_size=config.hidden_size,
                speech_token_size=6561,
                llm=encoder,
                sampling=ras_sampling,
            )
        state = torch.load(
            model_dir / "llm.pt", map_location="cpu", mmap=True, weights_only=True
        )
        self.llm.load_state_dict(state, strict=True, assign=True)
        # Meta initialization may leave nonpersistent rotary tensors on meta.
        # The Qwen constructor derives them from config in the normal device context.
        backbone = self.llm.llm.model.model
        backbone.rotary_emb = type(backbone.rotary_emb)(config)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.llm.to(device=self.device, dtype=dtype).eval()

        self.tokenizer = get_qwen_tokenizer(str(qwen_dir), True).tokenizer
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.speech_tokenizer = onnxruntime.InferenceSession(
            str(model_dir / "speech_tokenizer_v2.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._cached_audio = None

    def _speech_tokens(self, value: Audio) -> Tensor:
        import numpy as np
        import torchaudio.functional
        from whisper import log_mel_spectrogram

        audio, sample_rate = value.waveform, value.sample_rate

        version = None if audio.is_inference() else audio._version
        if self._cached_audio is not None:
            previous, rate, previous_version, tokens = self._cached_audio
            if version is not None and previous() is audio and rate == sample_rate and version == previous_version:
                return tokens

        waveform = audio.detach().to(device="cpu", dtype=torch.float32)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
        mel_input, length_input = self.speech_tokenizer.get_inputs()
        token_chunks = []
        # The official tokenizer supports chunks up to 30 seconds.
        for chunk in waveform.split(30 * 16000):
            if chunk.numel() < 400:
                chunk = F.pad(chunk, (0, 400 - chunk.numel()))
            mel = log_mel_spectrogram(chunk.unsqueeze(0), n_mels=128)
            token_ids = self.speech_tokenizer.run(None, {
                mel_input.name: mel.numpy(),
                length_input.name: np.array([mel.shape[-1]], dtype=np.int32),
            })[0]
            token_chunks.append(torch.as_tensor(token_ids.flatten(), dtype=torch.long))
        tokens = torch.cat(token_chunks).unsqueeze(0).to(self.device)
        if tokens.numel() == 0:
            raise ValueError("CosyVoice2 produced no speech tokens for the waveform.")
        self._cached_audio = (ref(audio), sample_rate, version, tokens)
        return tokens

    def log_prob(self, audio: Audio, *, text: str) -> Tensor:
        """log p(encode(y), EOS | x)"""
        return self.log_probs(audio, text=text).sum()

    def log_probs(self, audio: Audio, *, text: str) -> Tensor:
        """Per-step log probabilities, with EOS as the final entry."""
        log_probs, _, _ = self._score(audio, text=text)
        return log_probs

    def frame_scores(
        self, audio: Audio, *, text: str, align: bool = False
    ) -> tuple[Tensor, Tensor | None, list[str]]:
        """READ frame NLL (without EOS), attention, and text pieces."""
        log_probs, attention, pieces = self._score(audio, text=text, align=align)
        return -log_probs[:-1], attention, pieces

    def prepare_text(self, text: str) -> str:
        """Run pre-normalizer hook (`*_prenormed`) followed by CosyVoice2 text_frontend."""
        text = self.text_normalizer(text)
        if self.text_frontend and self._text_frontend is not None:
            text = self._text_frontend.normalize(text)
        return text

    @torch.inference_mode()
    def _score(
        self, audio: Audio, *, text: str, align: bool = False
    ) -> tuple[Tensor, Tensor | None, list[str]]:
        text = self.prepare_text(text)
        speech_ids = self._speech_tokens(audio)
        encoding = self.tokenizer(
            text, return_tensors="pt", return_offsets_mapping=align
        )
        text_ids = encoding.input_ids.to(self.device)
        text_count = text_ids.size(1)
        speech_count = speech_ids.size(1)
        backbone = self.llm.llm.model.model
        mode = "eager" if align and text_count else "sdpa"
        backbone.config._attn_implementation = mode

        # CosyVoice2's unistream path conditions on the complete text.
        special = self.llm.llm_embedding.weight
        token_inputs = torch.cat((
            special[self.llm.sos_eos].view(1, 1, -1),
            backbone.embed_tokens(text_ids),
            special[self.llm.task_id].view(1, 1, -1),
            self.llm.speech_embedding(speech_ids),
        ), dim=1)
        output = backbone(
            inputs_embeds=token_inputs, use_cache=False, output_attentions=align and bool(text_count)
        )

        # The task token predicts the first observed speech token. The last
        # observed speech token predicts EOS, which is outside READ's frame sum.
        prediction_start = text_count + 1
        hidden = output.last_hidden_state[:, prediction_start : prediction_start + speech_count + 1]
        logits = self.llm.llm_decoder(hidden).float()
        targets = torch.cat((
            speech_ids, speech_ids.new_full((1, 1), self.llm.speech_token_size)
        ), dim=1)
        log_probs = logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).reshape(-1)
        if not align:
            return log_probs.cpu(), None, []
        if not text_count:
            return log_probs.cpu(), log_probs.new_empty((speech_count, 0), device="cpu"), []

        # Attention rows correspond to observed speech positions, one position
        # after their prediction logits. Columns cover text tokens only.
        speech_start = prediction_start + 1
        speech_rows = slice(speech_start, speech_start + speech_count)
        text_columns = slice(1, text_count + 1)
        if self.alignment_heads:
            head_weights = [
                output.attentions[layer][0, head, speech_rows, text_columns].float()
                for layer, head in self.alignment_heads
            ]
            attention = torch.stack(head_weights).mean(0)
        else:
            layer_weights = [
                weights[0, :, speech_rows, text_columns].mean(0, dtype=torch.float32)
                for weights in output.attentions
            ]
            attention = torch.stack(layer_weights).mean(0)

        # Include byte-level BPE gaps up to each token's end and avoid emitting
        # duplicate characters when adjacent tokens overlap on a Unicode codepoint.
        pieces = []
        previous_end = 0
        for _, end in encoding.offset_mapping[0].tolist():
            end = max(end, previous_end)
            pieces.append(text[previous_end:end])
            previous_end = end
        pieces[-1] += text[previous_end:]
        return log_probs.cpu(), attention.cpu(), pieces
