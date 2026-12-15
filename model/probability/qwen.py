"""Text probabilities from the original Qwen2 base model."""

from dataclasses import dataclass

import torch
from torch import Tensor

from model.probability.models import TextPrior


@dataclass(frozen=True)
class TextTokenScore:
    start: int
    end: int
    log_prob: float


class _QwenBaseTextPrior(TextPrior):
    """p(x | C) from Qwen base checkpoint, without a chat template."""

    def __init__(
        self, model_name: str, *, device: str = "cuda"
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        target = torch.device(device)
        dtype = torch.float16 if target.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(target).eval()
        self.bos_id = self.model.config.bos_token_id
        self.eos_id = self.tokenizer.eos_token_id
        if self.bos_id is None:
            self.bos_id = self.eos_id
        if self.bos_id is None or self.eos_id is None:
            raise ValueError("Qwen tokenizer must define BOS/EOS")

    def _ids(self, text: str) -> Tensor:
        return self.tokenizer(
            text, add_special_tokens=False, return_tensors="pt"
        ).input_ids[0]

    def _inputs(self, text_ids: Tensor, context: str) -> tuple[Tensor, int]:
        context_ids = self._ids(context.rstrip() + "\n") if context.strip() else text_ids[:0]
        limit = int(getattr(self.model.config, "max_position_embeddings", 32768))
        room = limit - len(text_ids) - 1
        if room < 0:
            raise ValueError("Text exceeds the Qwen context window")
        context_ids = context_ids[-room:] if room else context_ids[:0]
        device = self.model.get_input_embeddings().weight.device
        sequence = torch.cat((
            text_ids.new_tensor([self.bos_id]), context_ids, text_ids
        )).to(device=device, dtype=torch.long)
        return sequence.unsqueeze(0), 1 + len(context_ids)

    @torch.inference_mode()
    def log_probs(
        self, text: str, *, context: str = "", include_eos: bool = True
    ) -> Tensor:
        """Terms log p(x_i | C, x_<i), optionally followed by text EOS."""
        text_ids = self._ids(text)
        inputs, start = self._inputs(text_ids, context)
        targets = text_ids.to(inputs.device)
        positions = torch.arange(start - 1, start + len(text_ids) - 1, device=inputs.device)
        if include_eos:
            targets = torch.cat((targets, targets.new_tensor([self.eos_id])))
            positions = torch.cat((positions, positions.new_tensor([start + len(text_ids) - 1])))
        hidden = self.model.model(input_ids=inputs, use_cache=False).last_hidden_state[0]
        logits = self.model.lm_head(hidden[positions]).float()
        return logits.log_softmax(dim=-1).gather(-1, targets[:, None]).flatten().cpu()

    def log_prob(self, text: str, *, context: str = "") -> Tensor:
        """log p(x, EOS | C)."""
        return self.log_probs(text, context=context).sum()

    def token_scores(self, text: str, *, context: str = "") -> list[TextTokenScore]:
        """Current-text token scores and character offsets; EOS is excluded."""
        encoding = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        scores = self.log_probs(text, context=context, include_eos=False).tolist()
        offsets = encoding.offset_mapping
        if len(scores) != len(offsets):
            raise ValueError("Qwen token scores and offsets disagree")
        return [
            TextTokenScore(int(start), int(end), float(score))
            for (start, end), score in zip(offsets, scores, strict=True)
        ]


class Qwen2BaseTextPrior(_QwenBaseTextPrior):
    """p(x | C) from a Qwen2 base checkpoint."""

    def __init__(self, model_name: str = "Qwen/Qwen2-0.5B", *, device: str = "cuda"):
        super().__init__(model_name, device=device)


class Qwen3BaseTextPrior(_QwenBaseTextPrior):
    """p(x | C) from a Qwen3 base checkpoint."""

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B-Base", *, device: str = "cuda"):
        super().__init__(model_name, device=device)
