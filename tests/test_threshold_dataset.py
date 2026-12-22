"""Calibration must not silently reinterpret mislabeled examples."""

import pytest

from tools.tune_threshold import LabeledPair, evaluate_dataset, load_dataset_from_csv


def test_csv_supports_bom_trimmed_headers_and_explicit_boolean_aliases(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("query_a ,query_b ,label\n first , second ,yes\nthird,fourth,0\n",
                    encoding="utf-8-sig")
    assert load_dataset_from_csv(str(path)) == [
        LabeledPair("first", "second", True), LabeledPair("third", "fourth", False),
    ]


@pytest.mark.parametrize("row", ["one,two,maybe", "one,two,", " ,two,true"])
def test_csv_rejects_missing_queries_and_ambiguous_labels(tmp_path, row):
    path = tmp_path / "pairs.csv"
    path.write_text("query_a,query_b,should_hit\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV line 2"):
        load_dataset_from_csv(str(path))


@pytest.mark.parametrize("step", [0, -1, 1e-8, True, "0.1", float("inf"), float("nan")])
def test_invalid_threshold_steps_fail_before_embedding(step):
    class NoCalls:
        def embed(self, text):
            raise AssertionError("invalid step must not embed data")

    with pytest.raises(ValueError, match="step"):
        evaluate_dataset([LabeledPair("one", "two", True)], embedder=NoCalls(), step=step)


def test_empty_dataset_cannot_produce_a_safe_recommendation():
    with pytest.raises(ValueError, match="dataset"):
        evaluate_dataset([])


def test_missing_explicit_csv_does_not_fall_back_to_demo_data(tmp_path, monkeypatch, capsys):
    from tools.tune_threshold import main

    monkeypatch.setattr("sys.argv", ["tune_threshold", "--csv", str(tmp_path / "missing.csv")])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "does not exist" in capsys.readouterr().err
