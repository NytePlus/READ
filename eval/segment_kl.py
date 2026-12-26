"""Product-form KL constraint for one utterance of independent segment choices."""
from typing import NamedTuple

import numpy as np


class SegmentSolution(NamedTuple):
    probabilities: np.ndarray
    beta: float
    divergence: float


def solve_segments(prior, costs, budget):
    """Tilt each row using one shared beta. Zero prior denotes a merged slot."""
    p, score = np.asarray(prior, float), np.asarray(costs, float)
    if p.ndim != 2 or p.shape != score.shape or p.size == 0:
        raise ValueError("Expected nonempty matching segment-by-system matrices")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid KL budget")
    if not np.isfinite(score).all() or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid costs or probabilities")
    if (p.sum(1) <= 0).any():
        raise ValueError("Every segment needs a supported candidate")
    p = p / p.sum(1, keepdims=True)
    if budget == 0:
        return SegmentSolution(p, np.inf, 0.)
    gap = score - np.where(p > 0, score, np.inf).min(1, keepdims=True)
    gap[p == 0] = 0.
    best = np.where(gap == 0, p, 0.)
    mass = best.sum(1, keepdims=True)
    limit = max(0., -float(np.log(mass).sum()))
    if limit <= budget:
        return SegmentSolution(best / mass, 0., limit)

    def tilt(t):
        weights = p * np.exp(-t * gap)
        z = weights.sum(1, keepdims=True)
        q = weights / z
        kl = -float(np.log(z).sum()) - t * float((gap * q).sum())
        return q, max(0., kl)

    # The frozen LM contexts make the joint score additive across segments.
    # d KL / dt = t * sum_s Var_qs(cost_s), with t = 1/beta.
    lo, hi = 0., 1. / gap.max()
    for _ in range(128):
        if tilt(hi)[1] >= budget:
            break
        lo, hi = hi, hi * 2
    else:
        raise ArithmeticError("Failed to bracket KL target")
    for _ in range(48):
        mid = (lo + hi) / 2
        if tilt(mid)[1] <= budget:
            lo = mid
        else:
            hi = mid
    q, kl = tilt(lo)
    if abs(kl - budget) > 1e-8:
        raise ArithmeticError("Inaccurate KL solution")
    return SegmentSolution(q, 1. / lo if lo else np.inf, kl)
