"""Select an original Whisper candidate using READ scores."""

TOP1_WEIGHT = 0.95


def select_candidate(scores: list[float], top1_weight: float = TOP1_WEIGHT) -> int:
    return min(range(len(scores)), key=lambda i: scores[i] * (top1_weight if i == 0 else 1.0))
