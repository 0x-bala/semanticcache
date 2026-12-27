"""Structured calibration output must agree with the human-readable report."""

import json

import pytest

from tools.tune_threshold import DEFAULT_DATASET, evaluate_dataset, main, recommend_threshold


def test_json_report_records_dataset_kind_and_exact_recommendation(tmp_path, monkeypatch, capsys):
    target = tmp_path / "scores.json"
    monkeypatch.setattr("sys.argv", ["tune_threshold", "--json-output", str(target),
                                     "--step", "0.1"])
    main()
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["dataset"] == {"kind": "demo", "pairs": len(DEFAULT_DATASET)}
    from semantic_cache import HashingEmbedder

    rows, _, _ = evaluate_dataset(DEFAULT_DATASET, embedder=HashingEmbedder(), step=0.1)
    recommendation = recommend_threshold(rows)
    assert report["recommended_threshold"] == recommendation.threshold
    assert len(report["thresholds"]) == len(rows)
    assert "f0_5_guard" in report["thresholds"][0]
    assert f"{recommendation.threshold:.2f}" in capsys.readouterr().out


def test_no_safe_threshold_is_represented_by_none():
    rows, _, _ = evaluate_dataset(DEFAULT_DATASET)
    unsafe = [row._replace(wrong_hits_guard=1) for row in rows]
    assert recommend_threshold(unsafe) is None


@pytest.mark.parametrize("minimum", [-0.1, 1.1, float("nan")])
def test_invalid_precision_floor_is_rejected(minimum):
    with pytest.raises(ValueError, match="min_precision"):
        recommend_threshold([], minimum)
