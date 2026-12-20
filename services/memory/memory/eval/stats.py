"""Uncertainty, so a 0.03 difference is never quoted as a result
(evaluation-audit.md E10).

Pure Python on purpose: the service has no numpy dependency and these
are a few hundred numbers.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


@dataclass
class Interval:
    mean: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.low:.3f}, {self.high:.3f}]"


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(values: Sequence[float], resamples: int = 1000, level: float = 0.95, seed: int = 0) -> Interval:
    """Percentile bootstrap of the mean over per-query values."""
    if not values:
        return Interval(0.0, 0.0, 0.0, 0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    lo = means[int((1 - level) / 2 * resamples)]
    hi = means[min(int((1 + level) / 2 * resamples), resamples - 1)]
    return Interval(mean(values), lo, hi, n)


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], resamples: int = 1000, seed: int = 0) -> Interval:
    """CI of mean(a - b) resampling *queries*, so the same queries are
    drawn for both backends -- the paired form."""
    if len(a) != len(b):
        raise ValueError("paired series must have the same length")
    diffs = [x - y for x, y in zip(a, b)]
    return bootstrap_ci(diffs, resamples=resamples, seed=seed)


def sign_test(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided exact sign test p-value on per-query differences; ties
    dropped. Distribution-free, which is what per-query 0/1 relevance
    flags call for."""
    if len(a) != len(b):
        raise ValueError("paired series must have the same length")
    wins = sum(1 for x, y in zip(a, b) if x > y)
    losses = sum(1 for x, y in zip(a, b) if x < y)
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
