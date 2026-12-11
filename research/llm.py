"""Model access for the research agents: completions that report token usage.

Every call returns a :class:`Completion` with the token counts reported by the
backend (Ollama's ``prompt_eval_count`` / ``eval_count``) and the wall time, so
each agent step can be traced with time, tokens and an estimated cost.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pipeline.llm import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, DEFAULT_SEED, OllamaLLM, strip_thinking

# Reference list prices in USD per million tokens (input, output), used to show
# what the same token counts would cost on a paid API. Local Ollama costs 0.
# Illustrative values: check the providers' pricing pages before relying on them.
REFERENCE_PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-4.5": (1.00, 5.00),
    "gpt-4o-mini": (0.15, 0.60),
}
DEFAULT_REFERENCE = "claude-haiku-4.5"


@dataclass(frozen=True)
class Completion:
    """One model answer with its usage."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class ChatLLM(Protocol):
    """Interface used by every research agent."""

    model: str

    def generate(self, prompt: str, *, max_tokens: int, json_mode: bool = False) -> Completion:
        """Return the model's answer to ``prompt`` with token usage."""
        ...


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token) for backends without usage data."""
    return max(1, len(text) // 4) if text else 0


def reference_cost(prompt_tokens: int, completion_tokens: int, reference: str) -> float:
    """Cost in USD of the given usage at ``reference`` list prices."""
    price_in, price_out = REFERENCE_PRICES[reference]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


class OllamaChat(OllamaLLM):
    """Ollama client that returns usage; ``think`` off, ``temperature=0``, fixed seed."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 300.0,
        seed: int = DEFAULT_SEED,
        num_ctx: int = 8192,
    ) -> None:
        super().__init__(model, base_url, timeout, seed)
        self.num_ctx = num_ctx

    def generate(self, prompt: str, *, max_tokens: int, json_mode: bool = False) -> Completion:
        """Send one request; raise :class:`pipeline.llm.LLMError` on failure."""
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "seed": self.seed,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            body["format"] = "json"
        start = time.perf_counter()
        data = self.post(body)
        text = strip_thinking(data["response"])
        return Completion(
            text=text,
            prompt_tokens=int(data.get("prompt_eval_count") or estimate_tokens(prompt)),
            completion_tokens=int(data.get("eval_count") or estimate_tokens(text)),
            seconds=time.perf_counter() - start,
        )


Responder = Callable[[str], str]


class ScriptedLLM:
    """Offline model for tests and demos.

    ``responders`` maps a marker that appears in the prompt (each agent prompt
    starts with ``ROLE: <name>``) to a function producing the answer; usage is
    estimated from the text length. Records every prompt in ``prompts``.
    """

    model = "scripted"

    def __init__(self, responders: dict[str, Responder], latency: float = 0.0) -> None:
        self.responders = responders
        self.latency = latency
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def generate(self, prompt: str, *, max_tokens: int, json_mode: bool = False) -> Completion:
        """Answer with the first responder whose marker occurs in ``prompt``."""
        with self._lock:
            self.prompts.append(prompt)
        time.sleep(self.latency)
        for marker, respond in self.responders.items():
            if marker in prompt:
                text = respond(prompt)
                break
        else:
            text = "{}"
        return Completion(text, estimate_tokens(prompt), estimate_tokens(text), self.latency)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in ``text`` (models sometimes wrap it in prose)."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None
