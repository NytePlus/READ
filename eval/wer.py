"""Word error rate with Whisper English text normalization."""

from functools import lru_cache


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
def words(text: str) -> tuple[str, ...]:
    return tuple(normalizer()(text.replace("<unk>", " ").replace(" '", "'")).split())


def wer(pairs) -> str:
    total_edits = total_words = 0
    for reference, hypothesis in pairs:
        ref = words(reference)
        total_words += len(ref)
        total_edits += edits(ref, words(hypothesis))
    return f"{100 * total_edits / total_words:.2f}" if total_words else "—"
