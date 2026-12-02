"""Validate context values before deriving persistent cache partitions."""

import pytest

from semantic_cache import CacheContext


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_context_rejects_nonfinite_temperature(value):
    with pytest.raises(ValueError, match="finite"):
        CacheContext("tenant", "model", "v1", temperature=value).namespace()


@pytest.mark.parametrize("value", [True, False, "0.5"])
def test_context_rejects_nonnumeric_temperature(value):
    with pytest.raises(TypeError, match="temperature"):
        CacheContext("tenant", "model", "v1", temperature=value).namespace()


def test_different_valid_temperatures_remain_partitioned():
    assert (CacheContext("t", "m", "v", temperature=0.0).namespace()
            != CacheContext("t", "m", "v", temperature=0.5).namespace())
