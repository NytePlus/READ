"""Normalize READ scoring inputs and select an original Whisper candidate."""

import re
import unicodedata
from functools import lru_cache

TOP1_WEIGHT = 0.95
NUMBER = re.compile(r"[-+]?\d*\.?\d+|\d+%?")


@lru_cache(maxsize=1)
def _normalizer():
    from eval.vendor.hyporadise_normalizers.english import EnglishTextNormalizer

    return EnglishTextNormalizer()


def normalize_candidate(text: str, language: str = "en") -> str:
    """Apply candidate normalization before CosyVoice2 scoring."""
    if language != "en":
        cleaned = " ".join(unicodedata.normalize("NFKC", text).split())
        return cleaned or "<UNK>"
    from num2words import num2words

    normalized = _normalizer()(text)
    try:
        spoken = NUMBER.sub(lambda match: num2words(match.group()), normalized)
        normalized = spoken.replace("%", " percent")
    except (ArithmeticError, ValueError, TypeError, NotImplementedError):
        pass
    return normalized or "<UNK>"


def select_candidate(scores: list[float], top1_weight: float = TOP1_WEIGHT) -> int:
    return min(range(len(scores)), key=lambda i: scores[i] * (top1_weight if i == 0 else 1.0))
