"""Gate language evidence by its KL shift from the acoustic distribution."""
import numpy as np


def distinct(pairs, norms, scores):
    """Retain the lowest READ realization per normalized candidate."""
    best = {}
    for (read, text), norm in zip(pairs, norms, strict=True):
        value = (read, text)
        if norm not in best or value < best[norm]:
            best[norm] = value
    return sorted((r, t, scores[n][0]) for n, (r, t) in best.items())


class Gate:
    """One shared LM scale per utterance. Rows are disputed segments."""

    def __init__(self, read, lm_cost, owners, n):
        self.r = np.asarray(read, dtype=float)
        self.l = np.asarray(lm_cost, dtype=float)
        self.owner = np.asarray(owners, dtype=int)
        self.n = n
        if (self.r.ndim != 2 or self.r.shape != self.l.shape
                or self.owner.shape != (len(self.r),) or np.any(self.owner < 0)
                or np.any(self.owner >= n) or not np.isfinite(self.l).all()
                or not np.isfinite(self.r.min(1)).all() or np.isnan(self.r).any()):
            raise ValueError("Invalid segments or owners")
        self.valid = np.isfinite(self.r)
        self.logp = self.normalize(-self.r)
        self.shift = self.divergence(np.ones(n))

    @staticmethod
    def normalize(x):
        x = x - x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    def pick(self, scale):
        return np.argmin(self.r + self.l * scale[self.owner, None], axis=1)

    def divergence(self, scale):
        logq = self.normalize(-self.r - self.l * scale[self.owner, None])
        ratio = np.subtract(logq, self.logp, where=self.valid, out=np.zeros_like(logq))
        terms = (np.exp(logq) * ratio).sum(1)
        return np.bincount(self.owner, weights=terms.clip(min=0.), minlength=self.n)

    def scales(self, budget, soft):
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("Expected finite nonnegative budget")
        if budget == 0:
            return np.zeros(self.n)
        active = self.shift > budget
        result = (~active).astype(float)
        if not soft or not active.any():
            return result
        # D(q_t || p) increases with t, with derivative t * sum Var_q(L).
        mask = active[self.owner]
        sub = Gate(self.r[mask], self.l[mask], np.cumsum(active)[self.owner[mask]] - 1,
                   int(active.sum()))
        lo, hi = np.zeros(sub.n), np.ones(sub.n)
        for _ in range(38):
            mid = (lo + hi) / 2
            ok = sub.divergence(mid) <= budget
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        result[active] = lo
        return result
