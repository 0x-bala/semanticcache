"""Configuration errors must fail before allocation or remote calls."""

import pytest

from semantic_cache import HashingEmbedder


@pytest.mark.parametrize("field", ["dim", "ngram"])
@pytest.mark.parametrize("value", [True, 8.5, "8", None])
def test_hashing_requires_integer_configuration(field, value):
    with pytest.raises(TypeError, match=field):
        HashingEmbedder(**{field: value})


def test_hashing_valid_configuration_still_embeds():
    embedder = HashingEmbedder(dim=64, ngram=2)
    assert embedder.embed("example query").shape == (64,)
