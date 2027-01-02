"""Segment language costs with one shared, causal prefill for all recognizers."""

from __future__ import annotations

import torch

from model.probability.bayes05 import HISTORY_TOKENS
from model.probability.qwen import Qwen2BaseTextPrior


class SegmentPrior(Qwen2BaseTextPrior):
    """Teacher-force each distinct prefix/continuation pair. No EOS or chat template."""

    def history_ids(self, context):
        """Keep the most recent history tokens, before the shared BOS and current segments."""
        return self.tokenizer.encode(context, add_special_tokens=False)[-HISTORY_TOKENS:]

    @torch.inference_mode()
    def losses(self, context: str, segments: list[dict], normalize, *, draft_texts=None) -> list[list[float]]:
        history = [self.bos_id] + self.history_ids(context)
        device = self.model.get_input_embeddings().weight.device
        cache = last = None
        assigned = {}
        draft = []
        result = []
        if draft_texts is not None and len(draft_texts) != len(segments):
            raise ValueError("Expected one draft per segment")
        for index, segment in enumerate(segments):
            prefix = " ".join(t for t in draft if t)
            names = [normalize(t) for t in segment["texts"]]
            if len(set(names)) == 1:
                result.append([0.0] * len(names))
            else:
                start = len(self.tokenizer.encode(prefix, add_special_tokens=False))
                for name in sorted(set(names)):
                    key = (prefix, name)
                    if key in assigned:
                        continue
                    tokens = self.tokenizer.encode(" ".join(filter(None, key)), add_special_tokens=False)
                    count = len(tokens) - start
                    assigned[key] = 0.0
                    if count <= 0:
                        continue
                    if cache is None:
                        for pos in range(0, len(history), 2048):
                            part = torch.tensor([history[pos : pos + 2048]], device=device)
                            out = self.model.model(input_ids=part, past_key_values=cache, use_cache=True)
                            cache = out.past_key_values
                            last = out.last_hidden_state[0, -1:]
                    cache.crop(len(history))
                    x = torch.tensor([tokens], device=device)
                    hidden = self.model.model(
                        input_ids=x, past_key_values=cache, use_cache=True
                    ).last_hidden_state
                    h = torch.cat([last, hidden[0, :-1]], dim=0)[-count:]
                    assigned[key] = sum(
                        torch.nn.functional.cross_entropy(
                            self.model.lm_head(a).float(), b, reduction="sum"
                        ).item()
                        for a, b in zip(h.split(128), x[0, -count:].split(128), strict=True)
                    )
                result.append([assigned[prefix, name] for name in names])
            if draft_texts is None:
                _, text = min(zip(segment["reads"], segment["texts"], strict=True))
            else:
                text = draft_texts[index]
            draft.append(normalize(text))
        return result
