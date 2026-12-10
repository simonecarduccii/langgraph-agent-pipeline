"""Language model backends: local Ollama and a deterministic fake for tests."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Literal, Protocol

Role = Literal["planner", "worker", "judge"]

DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")


class LLM(Protocol):
    """Minimal completion interface used by every node."""

    def complete(self, prompt: str, role: Role) -> str:
        """Return the model's text answer to ``prompt``."""
        ...


class OllamaLLM:
    """Client for a local Ollama server (``/api/generate``), standard library only."""

    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_OLLAMA_URL,
                 timeout: float = 300.0) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        """Return True if the server answers and the model is installed."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3) as resp:
                tags = json.load(resp)
        except (urllib.error.URLError, OSError, ValueError):
            return False
        names = {m.get("name") for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names

    def complete(self, prompt: str, role: Role) -> str:
        payload: dict = {"model": self.model, "prompt": prompt, "stream": False,
                         "options": {"temperature": 0}}
        if role == "judge":
            payload["format"] = "json"
        request = urllib.request.Request(
            f"{self.base_url}/api/generate", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as resp:
            text = json.load(resp)["response"]
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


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
            return "\n".join(f"{i}. {verb} {goal}" for i, verb in enumerate(
                ("Research key facts for:", "Draft recommendations for:",
                 "Identify risks and next steps for:"), start=1))
        if role == "judge":
            from pipeline.judge import heuristic_verdict

            verdict = heuristic_verdict(prompt.rsplit("Output:\n", 1)[-1])
            return json.dumps({"score": verdict.score, "reason": verdict.reason})
        return f"Completed: {_field(prompt, 'Task')}"


def _field(prompt: str, name: str) -> str:
    match = re.search(rf"^{name}: (.+)$", prompt, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""
