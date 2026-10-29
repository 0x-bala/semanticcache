import os


def test_ollama_host_is_pinned_to_a_closed_port():
    assert os.environ["OLLAMA_HOST"] == "http://127.0.0.1:9"
