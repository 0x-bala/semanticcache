"""Configuration errors must fail before allocation or remote calls."""

import pytest

from semantic_cache import HashingEmbedder, OllamaEmbedder


@pytest.mark.parametrize("field", ["dim", "ngram"])
@pytest.mark.parametrize("value", [True, 8.5, "8", None])
def test_hashing_requires_integer_configuration(field, value):
    with pytest.raises(TypeError, match=field):
        HashingEmbedder(**{field: value})


def test_hashing_valid_configuration_still_embeds():
    embedder = HashingEmbedder(dim=64, ngram=2)
    assert embedder.embed("example query").shape == (64,)


@pytest.mark.parametrize("dimensions", [0, -1, True, 4.5, "4", 65537])
def test_ollama_rejects_invalid_explicit_dimensions(dimensions):
    with pytest.raises(ValueError, match="dimensions"):
        OllamaEmbedder(dimensions=dimensions)


@pytest.mark.parametrize("timeout", [0, -1, True, "5", float("nan"), float("inf")])
def test_ollama_rejects_invalid_timeout_before_dimension_probe(timeout, monkeypatch):
    def unexpected_probe(self):
        raise AssertionError("invalid configuration must not contact provider")

    monkeypatch.setattr(OllamaEmbedder, "_probe_dimensions", unexpected_probe)
    with pytest.raises(ValueError, match="timeout"):
        OllamaEmbedder(timeout=timeout)
