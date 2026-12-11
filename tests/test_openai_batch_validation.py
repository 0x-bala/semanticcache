"""Malformed provider batches must not associate vectors with the wrong prompts."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from semantic_cache import OpenAIEmbedder


@pytest.mark.parametrize("indices", [[0], [0, 0], [0, 2], [None, 1], [True, 0]])
def test_openai_rejects_missing_duplicate_or_invalid_indices(indices):
    client = Mock()
    client.embeddings.create.return_value = SimpleNamespace(data=[
        SimpleNamespace(index=i, embedding=[1, 0, 0, 0]) for i in indices
    ])
    with pytest.raises(ValueError, match="index"):
        OpenAIEmbedder(client=client, dimensions=4).embed_batch(["one", "two"])


def test_openai_restores_order_from_valid_response_indices():
    client = Mock()
    client.embeddings.create.return_value = SimpleNamespace(data=[
        SimpleNamespace(index=1, embedding=[0, 1, 0, 0]),
        SimpleNamespace(index=0, embedding=[1, 0, 0, 0]),
    ])
    vectors = OpenAIEmbedder(client=client, dimensions=4).embed_batch(["one", "two"])
    assert np.array_equal(vectors, np.eye(4, dtype=np.float32)[:2])
