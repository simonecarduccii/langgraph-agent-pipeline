"""Event trace consumed by the dashboard.

Contract (do not change): the file is a JSON list of events shaped as
``{"t": ISO-8601, "type": <EVENT_TYPES>, "agente": str, "dettaglio": str}``,
plus ``"voto": number`` only on ``voto_giudice`` events.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVENT_TYPES = frozenset(
    {"piano", "lavoro_avviato", "output", "voto_giudice", "fallimento", "retry"}
)
DEFAULT_TRACE_PATH = Path.home() / ".config" / "dashboard" / "pipeline_trace.json"


class Trace:
    """Thread-safe event collector with atomic persistence."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_TRACE_PATH
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def emit(self, event_type: str, agent: str, detail: str, score: float | None = None) -> None:
        """Record one event; ``score`` is required for and only kept on ``voto_giudice``."""
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {event_type}")
        event: dict[str, Any] = {
            "t": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            "agente": agent,
            "dettaglio": str(detail),
        }
        if event_type == "voto_giudice":
            if score is None:
                raise ValueError("voto_giudice events need a score")
            event["voto"] = score
        with self._lock:
            self.events.append(event)

    def load(self) -> None:
        """Prepend the events already saved at ``path``, so a resumed session keeps its history.

        A missing or unreadable file leaves the trace unchanged.
        """
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(saved, list):
            with self._lock:
                self.events[:0] = [e for e in saved if isinstance(e, dict)]

    def count(self, event_type: str) -> int:
        """Return the number of recorded events of ``event_type``."""
        return sum(event["type"] == event_type for event in self.events)

    def save(self) -> None:
        """Write the events atomically: temporary file in the same directory, then rename."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".pipeline-trace-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                with self._lock:
                    json.dump(self.events, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
