"""Dependency-free metrics for cache traffic and labeled retrieval evaluations."""

from __future__ import annotations

import math
from dataclasses import dataclass


def cache_hit_rate(hits: int, misses: int) -> float:
    """Return hits divided by lookups, or zero when no lookups were observed."""
    total = hits + misses
    return hits / total if total else 0.0


@dataclass(frozen=True)
class ClassificationMetrics:
    """Labeled cache decisions; positive means a cached answer was served.

    Undefined rates return zero. These scores require ground-truth labels;
    traffic hit rate alone does not measure semantic correctness.
    """

    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0

    def __post_init__(self) -> None:
        counts = (self.true_positives, self.false_positives,
                  self.true_negatives, self.false_negatives)
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in counts):
            raise ValueError("confusion-matrix counts must be nonnegative integers")

    @property
    def precision(self) -> float:
        """Fraction of served answers that were labeled correct."""
        return cache_hit_rate(self.true_positives, self.false_positives)

    @property
    def recall(self) -> float:
        """Fraction of labeled reusable answers that were served."""
        return cache_hit_rate(self.true_positives, self.false_negatives)

    @property
    def false_positive_rate(self) -> float:
        """Fraction of non-reusable examples incorrectly served from cache."""
        return cache_hit_rate(self.false_positives, self.true_negatives)

    @property
    def accuracy(self) -> float:
        """Fraction of all examples whose hit/miss decision was correct."""
        return cache_hit_rate(self.true_positives + self.true_negatives,
                              self.false_positives + self.false_negatives)

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall."""
        return self.f_beta(1.0)

    def f_beta(self, beta: float = 0.5) -> float:
        """Return F-beta; beta below one gives precision more weight."""
        if (
            isinstance(beta, bool) or not isinstance(beta, (int, float))
            or not math.isfinite(beta) or beta <= 0
        ):
            raise ValueError("beta must be a positive finite number")
        # Scale by beta^-2 for large beta to avoid overflow while retaining
        # equivalent weighting of false positives and false negatives.
        weight = (1.0 / beta) ** 2 if beta >= 1 else beta ** 2
        if beta >= 1:
            numerator = (1 + weight) * self.true_positives
            denominator = numerator + weight * self.false_positives + self.false_negatives
        else:
            numerator = (1 + weight) * self.true_positives
            denominator = numerator + self.false_positives + weight * self.false_negatives
        return numerator / denominator if denominator else 0.0

    def as_dict(self) -> dict[str, int | float]:
        """Return JSON-compatible counts and derived scores."""
        return {
            "true_positives": self.true_positives, "false_positives": self.false_positives,
            "true_negatives": self.true_negatives, "false_negatives": self.false_negatives,
            "precision": self.precision, "recall": self.recall,
            "false_positive_rate": self.false_positive_rate,
            "accuracy": self.accuracy, "f1": self.f1, "f0_5": self.f_beta(0.5),
        }
