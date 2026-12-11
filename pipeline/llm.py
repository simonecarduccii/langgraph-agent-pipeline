"""Language model backends: local Ollama and a deterministic fake for tests."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Literal, Protocol

Role = Literal["planner", "worker", "judge"]

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
DEFAULT_SEED = 0

# Output caps per role, in tokens. The worker prompt asks for at most 120 words
# (about 160 tokens); the judge answers with one short JSON object. Capping
# generation keeps a chatty model from spending seconds on text nobody reads.
MAX_TOKENS: dict[Role, int] = {"planner": 160, "worker": 256, "judge": 96}

_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


class LLMError(RuntimeError):
    """The model backend could not produce an answer (network, HTTP or payload error)."""


class LLM(Protocol):
    """Minimal completion interface used by every node."""

    def complete(self, prompt: str, role: Role) -> str:
        """Return the model's text answer to ``prompt``."""
        ...


class OllamaLLM:
    """Client for a local Ollama server (``/api/generate``), standard library only.

    Requests are reproducible (``temperature=0`` and a fixed ``seed``), reasoning
    models answer directly (``think=False``) and output length is capped per role.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 300.0,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.seed = seed

    def is_available(self) -> bool:
        """Return True if the server answers and the model is installed."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3) as resp:
                tags = json.load(resp)
        except (urllib.error.URLError, OSError, ValueError):
            return False
        names = {m.get("name") for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names

    def payload(self, prompt: str, role: Role) -> dict[str, Any]:
        """Build the ``/api/generate`` request body for ``role``."""
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {"temperature": 0, "seed": self.seed, "num_predict": MAX_TOKENS[role]},
        }
        if role == "judge":
            body["format"] = "json"
        return body

    def complete(self, prompt: str, role: Role) -> str:
        """Send one non-streaming request; raise :class:`LLMError` on any failure."""
        return strip_thinking(self.post(self.payload(prompt, role))["response"])

    def post(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST ``body`` to ``/api/generate``; return the decoded reply or raise LLMError."""
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            raise LLMError(f"Ollama returned HTTP {exc.code} for model '{self.model}'") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise LLMError(f"cannot reach Ollama at {self.base_url}: {exc}") from exc
        except ValueError as exc:
            raise LLMError(f"Ollama sent a response that is not JSON: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("response"), str):
            raise LLMError(f"Ollama response has no 'response' text: {str(data)[:200]}")
        return data


def strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` blocks that some reasoning models still emit."""
    return _THINK_BLOCK.sub("", text).strip()


class FakeLLM:
    """Deterministic offline model.

    It sleeps ``latency`` seconds per call (to make parallelism measurable) and
    records the peak number of concurrent calls in ``max_active``.
    """

    def __init__(self, latency: float = 0.05) -> None:
        self.latency = latency
        self.calls = 0
        self.max_active = 0
        self._active = 0
        self._lock = threading.Lock()

    def complete(self, prompt: str, role: Role) -> str:
        """Return a canned answer for ``role`` after ``latency`` seconds."""
        with self._lock:
            self.calls += 1
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            time.sleep(self.latency)
            return self._answer(prompt, role)
        finally:
            with self._lock:
                self._active -= 1

    @staticmethod
    def _answer(prompt: str, role: Role) -> str:
        if role == "planner":
            goal = _field(prompt, "Goal")
            verbs = (
                "Research key facts for:",
                "Draft recommendations for:",
                "Identify risks and next steps for:",
            )
            return "\n".join(f"{i}. {verb} {goal}" for i, verb in enumerate(verbs, start=1))
        if role == "judge":
            from pipeline.judge import heuristic_verdict  # noqa: PLC0415 - judge imports llm

            verdict = heuristic_verdict(prompt.rsplit("Output:\n", 1)[-1])
            return json.dumps({"score": verdict.score, "reason": verdict.reason})
        return f"Completed: {_field(prompt, 'Task')}"


def _field(prompt: str, name: str) -> str:
    match = re.search(rf"^{name}: (.+)$", prompt, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""
