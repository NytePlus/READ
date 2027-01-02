"""Shared history normalization and pure Bayesian decoding for five paths."""

import math
import re

WEIGHT = 2.5
HISTORY_TOKENS = 4096
UNIT = re.compile(r"[a-zA-Z0-9']+|[\u4e00-\u9fff]")


def normalize(text):
    """Same normalized casing on history, preceding segments and all candidates."""
    return " ".join(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9'\s]", " ", text).lower().split()).title()


def context(history):
    """Normalize before tokenization. SegmentPrior alone limits the history to 4096 tokens."""
    return normalize(history) + "\n\n"


def validate_checkpoint(config):
    if (config.model_type, config.hidden_size, config.num_hidden_layers, config.vocab_size) != (
        "qwen2", 896, 24, 151936
    ):
        raise ValueError("Expected a local Qwen2-0.5B base model")


def decode(segments, losses, weight=WEIGHT):
    """Minimize READ + weight × NLL across all five paths. Break ties independently of source."""
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Expected a finite nonnegative weight")
    parts, trace = [], []
    for seg, nll in zip(segments, losses, strict=True):
        texts, reads = seg["texts"], seg["reads"]
        if len(texts) != 5 or len(reads) != 5 or len(nll) != 5:
            raise ValueError("Expected five alternatives")
        if not all(math.isfinite(v) and v >= 0 for v in (*reads, *nll)):
            raise ValueError("Expected finite nonnegative costs")
        costs = [read + weight * loss for read, loss in zip(reads, nll, strict=True)]
        j = min(range(5), key=lambda i: (costs[i], reads[i], texts[i]))
        trace.append(dict(index=j, costs=costs, reads=reads, losses=nll))
        parts.append(texts[j])
    return " ".join(filter(None, parts)), trace
