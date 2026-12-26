"""Online, positive weights for a finite *batch token mean* at a random horizon.

All probability arithmetic happens on the host in float64. Only past and
currently visible token counts enter the decision. Draw u independently of
generation, once per joint batch and share it across DP ranks.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Rule:
    cut: int
    seen: int
    upper: int
    cdf: float
    mass: float
    old: float
    new: float
    previous_cut: int

    def coeff(self, position):
        """Coefficient for a one-based token position at this stop."""
        if not 1 <= position <= self.cut or self.mass <= 0.:
            raise ValueError("Not visible at this stop")
        return self.old if position <= self.previous_cut else self.new


class Horizon:
    """Release nondecreasing per-token mass subject to a completion bound."""
    def __init__(self, limit=256):
        if limit < 1:
            raise ValueError("Positive token limit required")
        self.limit = limit
        self.cut = self.seen = self.cdf = self.credit = 0
        self.upper = math.inf

    def observe(self, cut, seen, alive, cap=1.):
        if not (self.cut < cut <= self.limit and seen >= max(1,self.seen) and
                0 <= alive and 0 <= cap <= 1):
            raise ValueError("Invalid frontier")
        remaining = (self.limit-cut)*alive
        upper = seen+remaining
        if upper > self.upper:
            raise ValueError("Completion bound must be nonincreasing")
        # cap optionally reserves a fixed probability of continuing for variance control.
        cdf = 1. if not remaining else min(seen/upper, cap)
        credit = cdf/seen
        if credit < self.credit-1e-15:
            raise ValueError("This cap would produce negative weights")
        mass = cdf-self.cdf
        old = max(0., credit-self.credit)/mass if mass > 0 else 0.
        new = credit/mass if mass > 0 else 0.
        rule = Rule(cut, seen, upper, cdf, mass, old, new, self.cut)
        self.cut, self.seen, self.upper = cut, seen, upper
        self.cdf, self.credit = cdf, credit
        return rule


def enumerate_stops(lengths, ended, cuts, limit, cap=1.):
    """Offline audit only. Actual training calls observe one frontier at a time."""
    if (len(lengths) != len(ended) or not cuts or cuts[-1] != limit or
            any(not 1 <= l <= limit or (l < limit and not e) for l,e in zip(lengths,ended))):
        raise ValueError("Incomplete rollout used as a reference")
    state = Horizon(limit)
    for j in cuts:
        n = sum(min(l,j) for l in lengths)
        a = sum(l > j or (l == j and not e) for l,e in zip(lengths,ended))
        r = state.observe(j,n,a,cap if len(cuts)==2 else 1.)
        if r.mass:
            yield r
        if r.cdf == 1.:
            break
