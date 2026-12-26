"""Labeled retrieval scores must handle empty and imbalanced evaluations."""

import json

import pytest

from semantic_cache.metrics import ClassificationMetrics


def test_metrics_use_ground_truth_confusion_counts():
    metrics = ClassificationMetrics(8, 2, 18, 2)
    assert metrics.precision == 0.8
    assert metrics.recall == 0.8
    assert metrics.false_positive_rate == 0.1
    assert metrics.accuracy == pytest.approx(26 / 30)
    assert metrics.f1 == pytest.approx(0.8)
    assert json.loads(json.dumps(metrics.as_dict()))["true_positives"] == 8


def test_empty_evaluation_has_no_success_score():
    assert all(value == 0 for value in ClassificationMetrics().as_dict().values())


def test_precision_weighted_score_and_extreme_beta_remain_finite():
    metrics = ClassificationMetrics(1, 0, 100, 9)
    assert metrics.f_beta(0.5) > metrics.f1
    assert metrics.f_beta(1e300) == pytest.approx(metrics.recall)
    assert metrics.f_beta(1e-300) == pytest.approx(metrics.precision)


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_confusion_counts_are_rejected(value):
    with pytest.raises(ValueError, match="counts"):
        ClassificationMetrics(false_positives=value)


@pytest.mark.parametrize("beta", [0, -1, True, float("nan"), float("inf")])
def test_invalid_beta_is_rejected(beta):
    with pytest.raises(ValueError, match="beta"):
        ClassificationMetrics().f_beta(beta)
