"""Word error rate (en) and mixed error rate (zh / zh-en)."""

from utils import normalizer


def edits(reference: tuple[str, ...], hypothesis: tuple[str, ...]) -> int:
    costs = list(range(len(hypothesis) + 1))
    for ref_word in reference:
        current = [costs[0] + 1]
        for index, hyp_word in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, costs[index] + 1, costs[index - 1] + (ref_word != hyp_word)))
        costs = current
    return costs[-1]


def wer(pairs, *, language: str = "en") -> str:
    total_edits = total_words = 0
    for reference, hypothesis in pairs:
        ref = normalizer.wer(reference, language)
        total_words += len(ref)
        total_edits += edits(ref, normalizer.wer(hypothesis, language))
    return f"{100 * total_edits / total_words:.2f}" if total_words else "—"
