"""Shared fixtures: a tiny local HTTP server that imitates Ollama's API."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest


@dataclass
class FakeOllama:
    """Scriptable responses; records every ``/api/generate`` request body."""

    url: str = ""
    models: list[str] = field(default_factory=lambda: ["qwen3:8b"])
    status: int = 200
    raw_body: bytes | None = None
    answer: str = "ok"
    requests: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def fake_ollama() -> Iterator[FakeOllama]:
    state = FakeOllama()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:  # keep test output quiet
            pass

        def _send(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            models = [{"name": name} for name in state.models]
            self._send(200, json.dumps({"models": models}).encode())

        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            state.requests.append(json.loads(self.rfile.read(length)))
            if state.raw_body is not None:
                self._send(state.status, state.raw_body)
            else:
                self._send(state.status, json.dumps({"response": state.answer}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state
    server.shutdown()
    server.server_close()
