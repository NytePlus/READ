"""CosyVoice2 audio likelihoods and text priors."""

from pathlib import Path
from weakref import ref

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model.audio import Audio
from model.probability.models import AudioGivenText, NextFrameGivenText, NextTokenPrior, TextPrior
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
        log_probs, _, _ = self.log_probs_with_alignment(audio, text=text)
        return log_probs

    def prepare_text(self, text: str) -> str:
        """Run pre-normalizer hook (`*_prenormed`) followed by CosyVoice2 text_frontend."""
        text = self.text_normalizer(text)
        if self.text_frontend and self._text_frontend is not None:
            text = self._text_frontend.normalize(text)
        return text

    @torch.inference_mode()
    def log_probs_with_alignment(
        self, audio: Audio, *, text: str, align: bool = False
    ) -> tuple[Tensor, Tensor | None, list[str]]:
        """Step log probabilities including EOS, optional attention, and text pieces."""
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
        # observed speech token predicts EOS.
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


class CosyVoice2NextTokenPrior(NextTokenPrior):
    """p(x_i | x_<i), with a fixed BOS before the text history."""

    def __init__(
        self, model_dir: str | Path = 'weights/CosyVoice2-0.5B', *, device: str = 'cuda'
    ):
        from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
        from transformers import Qwen2Config, Qwen2ForCausalLM

        model_dir = Path(model_dir)
        qwen_dir = model_dir / 'CosyVoice-BlankEN'
        config = Qwen2Config.from_pretrained(qwen_dir)
        config._attn_implementation = 'sdpa'
        with torch.device('meta'):
            model = Qwen2ForCausalLM(config)
        state = torch.load(model_dir / 'llm.pt', map_location='cpu', mmap=True, weights_only=True)
        prefix = 'llm.model.'
        model.load_state_dict(
            {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)},
            strict=True, assign=True,
        )
        model.model.rotary_emb = type(model.model.rotary_emb)(config)
        model.tie_weights()
        target = torch.device(device)
        dtype = torch.float16 if target.type == 'cuda' else torch.float32
        model.to(device=target, dtype=dtype).eval()
        tokenizer = get_qwen_tokenizer(str(qwen_dir), True).tokenizer
        self._bind(model, tokenizer)

    @classmethod
    def from_audio_given_text(cls, audio_given_text: 'CosyVoice2AudioGivenText'):
        """Share an already loaded CosyVoice2 Qwen model and tokenizer."""
        prior = cls.__new__(cls)
        prior._bind(audio_given_text.llm.llm.model, audio_given_text.tokenizer)
        return prior

    def _bind(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.bos_id = model.config.bos_token_id
        # CosyVoice overrides config.eos_token_id in its official tokenizer.
        self.eos_id = tokenizer.eos_token_id
        size = model.config.vocab_size
        if any(value is None or not 0 <= value < size for value in (self.bos_id, self.eos_id)):
            raise ValueError('BOS and EOS must be valid text vocabulary IDs')

    def _input_ids(self, text_prefix: Tensor) -> Tensor:
        if text_prefix.ndim != 1 or (
            text_prefix.numel() and text_prefix.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError('Expected 1-D integer text IDs, without BOS or EOS')
        size = self.model.config.vocab_size
        if torch.any((text_prefix < 0) | (text_prefix >= size)):
            raise ValueError('Text ID is outside the vocabulary')
        if torch.any(text_prefix == self.eos_id):
            raise ValueError('Text history must not contain EOS')
        device = self.model.get_input_embeddings().weight.device
        prefix = text_prefix.to(device=device, dtype=torch.long)
        return torch.cat((prefix.new_tensor([self.bos_id]), prefix)).unsqueeze(0)

    @torch.inference_mode()
    def log_prob(self, value: int, *, text_prefix: Tensor) -> Tensor:
        """log p(x_i | x_<i); value may be EOS, history excludes BOS/EOS."""
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < self.model.config.vocab_size:
            raise ValueError('Expected a text vocabulary ID')
        inputs = self._input_ids(text_prefix)
        hidden = self.model.model(input_ids=inputs, use_cache=False).last_hidden_state[:, -1]
        logits = self.model.lm_head(hidden).float()
        return logits.log_softmax(dim=-1)[0, value].cpu()


class CosyVoice2TextPrior(TextPrior):
    """p(x) = product_i p(x_i | x_<i), including EOS."""

    def __init__(self, next_token_prior: CosyVoice2NextTokenPrior):
        self.next_token_prior = next_token_prior

    def log_prob(self, text: str) -> Tensor:
        """log p(x) = sum_i log p(x_i | x_<i)."""
        return self.log_probs(text).sum()

    @torch.inference_mode()
    def log_probs(self, text: str) -> Tensor:
        """One term per encoded text ID, followed by the EOS term."""
        prior = self.next_token_prior
        ids = prior.tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids[0]
        inputs = prior._input_ids(ids)
        targets = torch.cat((inputs[:, 1:], inputs.new_tensor([[prior.eos_id]])), dim=1)
        hidden = prior.model.model(input_ids=inputs, use_cache=False).last_hidden_state
        logits = prior.model.lm_head(hidden).float()
        return logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).reshape(-1).cpu()


class CosyVoice2NextFrameGivenText(NextFrameGivenText):
    """p(y_t | y_<t, x_<=kN), (k-1)M < t <= kM.

    Uses CosyVoice2's interleaved text/speech input layout. Chunk changes
    are scheduled, so fill/control symbols are not random audio outcomes.
    EOS is allowed only after the explicit text end marker is visible.
    """

    def __init__(
        self,
        audio_given_text: CosyVoice2AudioGivenText,
        *,
        text_chunk_size: int | None = None,
        audio_chunk_size: int | None = None,
    ):
        self.llm = audio_given_text.llm
        self.tokenizer = audio_given_text.tokenizer
        self.text_chunk_size = self.llm.mix_ratio[0] if text_chunk_size is None else text_chunk_size
        self.audio_chunk_size = self.llm.mix_ratio[1] if audio_chunk_size is None else audio_chunk_size
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1
               for n in (self.text_chunk_size, self.audio_chunk_size)):
            raise ValueError('Chunk lengths N and M must be positive integers')
        self.text_end_id = self.tokenizer.eos_token_id
        self.eos_id = self.llm.speech_token_size
        if self.text_end_id is None:
            raise ValueError('The tokenizer must define an explicit text end marker')

    @staticmethod
    def _check_ids(ids: Tensor, size: int):
        if ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError('Expected 1-D integer IDs')
        if torch.any((ids < 0) | (ids >= size)):
            raise ValueError('ID is outside the vocabulary')

    def _context(self, audio_prefix: Tensor, text_prefix: Tensor) -> tuple[Tensor, bool]:
        backbone = self.llm.llm.model.model
        n, m = self.text_chunk_size, self.audio_chunk_size
        self._check_ids(audio_prefix, self.eos_id)
        k = len(audio_prefix) // m + 1
        self._check_ids(text_prefix, backbone.embed_tokens.num_embeddings)
        ended = len(text_prefix) > 0 and int(text_prefix[-1]) == self.text_end_id
        if torch.any(text_prefix[:-1] == self.text_end_id):
            raise ValueError('Text end marker must be last')
        if len(text_prefix) > k * n or (not ended and len(text_prefix) != k * n):
            raise ValueError('Supply exactly k*N text IDs, or a shorter explicitly ended text')
        device = backbone.embed_tokens.weight.device
        text = text_prefix.to(device=device, dtype=torch.long)
        audio = audio_prefix.to(device=device, dtype=torch.long)
        special = self.llm.llm_embedding.weight
        pieces = [special[self.llm.sos_eos].view(1, 1, -1)]
        for block in range(k):
            chunk = text[block * n:(block + 1) * n]
            if len(chunk) and int(chunk[-1]) == self.text_end_id:
                pieces.append(backbone.embed_tokens(chunk[:-1].unsqueeze(0)))
                pieces.append(special[self.llm.task_id].view(1, 1, -1))
                pieces.append(self.llm.speech_embedding(audio[block * m:].unsqueeze(0)))
                break
            pieces.append(backbone.embed_tokens(chunk.unsqueeze(0)))
            pieces.append(self.llm.speech_embedding(audio[block * m:(block + 1) * m].unsqueeze(0)))
        return torch.cat(pieces, dim=1), ended

    @torch.inference_mode()
    def log_prob(
        self, value: Tensor, *, audio_prefix: Tensor, text_prefix: Tensor
    ) -> Tensor:
        """log p(y_t | y_<t, x_<=kN), over speech IDs and audio EOS."""
        if value.ndim != 0 or value.dtype not in (torch.int32, torch.int64):
            raise ValueError('Expected a scalar integer audio observation')
        index = int(value)
        if not 0 <= index <= self.eos_id:
            raise ValueError('Expected a speech ID or audio EOS')
        inputs, ended = self._context(audio_prefix, text_prefix)
        hidden = self.llm.llm.model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state[:, -1]
        # Condition on the fixed schedule: no spontaneous fill/control event.
        logits = self.llm.llm_decoder(hidden)[:, :self.eos_id + 1].float()
        if not ended:
            logits[:, self.eos_id] = -torch.inf
        return logits.log_softmax(dim=-1)[0, index].cpu()

    def log_probs(self, audio: Tensor, *, text: Tensor) -> Tensor:
        """One conditional term per supplied audio ID; append EOS explicitly."""
        self._check_ids(audio, self.eos_id + 1)
        self._check_ids(text, self.llm.llm.model.model.embed_tokens.num_embeddings)
        if torch.any(text[:-1] == self.text_end_id):
            raise ValueError('Text end marker must be last')
        if len(audio) == 0:
            raise ValueError('Expected a nonempty audio sequence')
        if torch.any(audio[:-1] == self.eos_id):
            raise ValueError('Audio EOS must be last')
        n, m = self.text_chunk_size, self.audio_chunk_size
        return torch.stack([
            self.log_prob(
                audio[t], audio_prefix=audio[:t], text_prefix=text[:(t // m + 1) * n]
            )
            for t in range(len(audio))
        ])
