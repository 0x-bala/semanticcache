"""Blank batch items follow the same zero-vector contract as single embeds."""

from unittest.mock import Mock

import numpy as np

from semantic_cache import OllamaEmbedder


def test_all_blank_batch_needs_no_provider_call():
    embedder = OllamaEmbedder(dimensions=4)
    embedder._post_json = Mock(side_effect=AssertionError("unexpected network call"))
    vectors = embedder.embed_batch(["", " \t "])
    assert np.array_equal(vectors, np.zeros((2, 4), dtype=np.float32))
    vectors[0][0] = 1
    assert vectors[1][0] == 0


def test_mixed_batch_only_sends_nonblank_text_and_restores_positions():
    embedder = OllamaEmbedder(dimensions=4)
    embedder._post_json = Mock(return_value={"embeddings": [[1, 0, 0, 0], [0, 1, 0, 0]]})
    vectors = embedder.embed_batch(["", "first", "  ", "second"])
    assert embedder._post_json.call_args.args[1]["input"] == ["first", "second"]
    assert np.array_equal(vectors, [[0, 0, 0, 0], [1, 0, 0, 0],
                                    [0, 0, 0, 0], [0, 1, 0, 0]])
