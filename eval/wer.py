"""Word error rate (en) and mixed error rate (zh / zh-en)."""

import re
import unicodedata
from functools import lru_cache

_MER_TOKEN = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+(?:'[a-z0-9]+)*")


def edits(reference: tuple[str, ...], hypothesis: tuple[str, ...]) -> int:
    costs = list(range(len(hypothesis) + 1))
    for ref_word in reference:
        current = [costs[0] + 1]
        for index, hyp_word in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, costs[index] + 1, costs[index - 1] + (ref_word != hyp_word)))
        costs = current
    return costs[-1]


@lru_cache(maxsize=1)
def normalizer():
    from whisper.normalizers import EnglishTextNormalizer

    return EnglishTextNormalizer()


@lru_cache(maxsize=16384)
def words(text: str, language: str = "en") -> tuple[str, ...]:
    if language == "en":
        return tuple(normalizer()(text.replace("<unk>", " ").replace(" '", "'")).split())
    cleaned = unicodedata.normalize("NFKC", text).replace("<unk>", " ").lower()
    return tuple(_MER_TOKEN.findall(cleaned))


def wer(pairs, *, language: str = "en") -> str:
    total_edits = total_words = 0
    for reference, hypothesis in pairs:
        ref = words(reference, language)
        total_words += len(ref)
        total_edits += edits(ref, words(hypothesis, language))
    return f"{100 * total_edits / total_words:.2f}" if total_words else "—"
