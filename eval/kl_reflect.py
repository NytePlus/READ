"""KL-constrained REFLECT on dense batches of equal-size candidate lists."""
from typing import NamedTuple

import numpy as np


class Solution(NamedTuple):
    probabilities: np.ndarray
    beta: np.ndarray
    divergence: np.ndarray


def _normalize(x):
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def _tilt(logp, gap, inverse_beta):
    logq = _normalize(logp - gap * inverse_beta[:, None])
    kl = (np.exp(logq) * (logq - logp)).sum(axis=1)
    return logq, np.maximum(kl, 0.)


def solve(log_asr, costs, budget):
    """Minimize E_q[cost] subject to KL(q || ASR) <= budget for each row.

    Inputs have shape (utterances, candidates). ASR log weights can be
    unnormalized. Budget is in nats. Only actual candidates should be passed.
    With tied optima, return the minimum-KL solution on the optimal face.
    """
    raw = np.asarray(log_asr, dtype=np.float64)
    scores = np.asarray(costs, dtype=np.float64)
    if raw.ndim != 2 or raw.shape != scores.shape or not raw.size:
        raise ValueError("Expected matching nonempty two-dimensional arrays")
    if not (np.isfinite(raw).all() and np.isfinite(scores).all()):
        raise ValueError("Expected finite ASR log weights and costs")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Expected a finite nonnegative KL budget")

    logp = _normalize(raw)
    gap = scores - scores.min(axis=1, keepdims=True)
    n = len(logp)
    if budget == 0:
        return Solution(np.exp(logp), np.full(n, np.inf), np.zeros(n))

    # At beta=0, condition the ASR on all minimizing candidates.
    restricted = np.where(gap == 0., logp, -np.inf)
    limit = np.maximum(-np.logaddexp.reduce(restricted, axis=1), 0.)
    q = np.exp(_normalize(restricted))
    beta = np.zeros(n)
    active = limit > budget
    if active.any():
        lp, g = logp[active], gap[active]
        # t=1/beta. d KL / dt = t Var_q(cost), so bisection is monotonic.
        hi = 1. / g.max(axis=1)
        lo = np.zeros_like(hi)
        for _ in range(128):
            below = _tilt(lp, g, hi)[1] < budget
            if not below.any():
                break
            lo[below] = hi[below]
            hi[below] *= 2
        else:
            raise ArithmeticError("Cannot bracket the KL budget")
        for _ in range(48):
            mid = (lo + hi) / 2
            feasible = _tilt(lp, g, mid)[1] <= budget
            lo = np.where(feasible, mid, lo)
            hi = np.where(feasible, hi, mid)
        logq, actual = _tilt(lp, g, lo)
        if np.max(np.abs(actual - budget)) > 1e-8:
            raise ArithmeticError("KL solver did not converge")
        q[active] = np.exp(logq)
        beta[active] = np.divide(1., lo, out=np.full_like(lo, np.inf), where=lo > 0)
        limit[active] = actual
    return Solution(q, beta, limit)
