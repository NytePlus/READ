"""Text priors from the Qwen language model in CosyVoice2's llm.pt."""

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from model.models import NextTokenPrior, TextPrior

if TYPE_CHECKING:
    from model.cosyvoice_backend import CosyVoice2AudioGivenText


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
