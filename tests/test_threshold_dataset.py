"""Calibration must not silently reinterpret mislabeled examples."""

import pytest

from tools.tune_threshold import LabeledPair, load_dataset_from_csv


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
