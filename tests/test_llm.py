"""OllamaLLM against a local fake server, plus an opt-in real-Ollama smoke test."""

from __future__ import annotations

import os

import pytest

from pipeline.llm import DEFAULT_MODEL, LLMError, OllamaLLM, strip_thinking

DEAD_URL = "http://127.0.0.1:9"  # discard port: nothing listens there


def test_request_is_reproducible_and_capped(fake_ollama):
    llm = OllamaLLM("qwen3:8b", fake_ollama.url, seed=7)
    assert llm.complete("hello", role="worker") == "ok"
    llm.complete("score this", role="judge")
    worker, judge = fake_ollama.requests
    assert worker["think"] is False and worker["stream"] is False
    assert worker["options"] == {"temperature": 0, "seed": 7, "num_predict": 256}
    assert "format" not in worker
    assert judge["format"] == "json" and judge["options"]["num_predict"] == 96


def test_thinking_blocks_are_stripped(fake_ollama):
    fake_ollama.answer = "<think>hmm\nlong</think>\n  final answer "
    assert OllamaLLM("qwen3:8b", fake_ollama.url).complete("q", role="worker") == "final answer"
    assert strip_thinking("no tags") == "no tags"


def test_http_error_is_wrapped(fake_ollama):
    fake_ollama.status = 404
    fake_ollama.raw_body = b'{"error": "model not found"}'
    with pytest.raises(LLMError, match="HTTP 404"):
        OllamaLLM("missing", fake_ollama.url).complete("q", role="worker")


@pytest.mark.parametrize(
    ("body", "message"),
    [(b"not json", "not JSON"), (b'{"done": true}', "no 'response'"), (b"[1]", "no 'response'")],
)
def test_bad_payload_is_wrapped(fake_ollama, body, message):
    fake_ollama.raw_body = body
    with pytest.raises(LLMError, match=message):
        OllamaLLM("qwen3:8b", fake_ollama.url).complete("q", role="planner")


def test_unreachable_server():
    llm = OllamaLLM("qwen3:8b", DEAD_URL, timeout=2)
    assert llm.is_available() is False
    with pytest.raises(LLMError, match="cannot reach Ollama"):
        llm.complete("q", role="worker")


def test_is_available_matches_latest_tag(fake_ollama):
    fake_ollama.models = ["llama3.2:latest"]
    assert OllamaLLM("llama3.2", fake_ollama.url).is_available()
    assert not OllamaLLM("qwen3:8b", fake_ollama.url).is_available()


@pytest.mark.ollama
def test_real_ollama_smoke():
    llm = OllamaLLM(os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL))
    if not llm.is_available():
        pytest.skip("Ollama not reachable")
    assert llm.complete("Reply with the single word: pong", role="worker")
