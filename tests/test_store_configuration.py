"""Store configuration must fail before opening a database."""

import pytest

from semantic_cache import SQLiteStore


@pytest.mark.parametrize("field", ["embedding_dim", "max_entries", "ann_threshold"])
@pytest.mark.parametrize("value", [True, 0, -1, 4.5, "4"])
def test_store_rejects_invalid_integer_options_without_creating_file(tmp_path, field, value):
    path = tmp_path / "should-not-exist.db"
    with pytest.raises(ValueError, match=field):
        SQLiteStore(path=str(path), **{field: value})
    assert not path.exists()


@pytest.mark.parametrize("field,value", [("ann_backend", "unknown"), ("eviction_policy", None)])
def test_store_rejects_unknown_backend_configuration(field, value):
    with pytest.raises(ValueError, match=field):
        SQLiteStore(**{field: value})
