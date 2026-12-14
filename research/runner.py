"""Research sessions: start, pause for human approval, resume (also from another process)."""

from __future__ import annotations

import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from pipeline.trace import Trace
from research.graph import ResearchConfig, build_research_graph
from research.llm import ChatLLM
from research.retrieval import Retriever
from research.state import StepRecord
from research.tools import Toolbox

KINDS = ("answer", "article")


def summarize_steps(steps: list[StepRecord]) -> dict[str, Any]:
    """Totals and per-agent aggregates of a run's step records."""
    per_agent: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for step in steps:
        agg = per_agent[step["agent"]]
        agg["steps"] += 1
        for key in (
            "seconds",
            "tool_seconds",
            "llm_calls",
            "prompt_tokens",
            "completion_tokens",
            "cost_usd",
            "reference_cost_usd",
        ):
            agg[key] += float(step[key])  # type: ignore[literal-required,unused-ignore]
    totals: dict[str, float] = defaultdict(float)
    for agg in per_agent.values():
        for key, value in agg.items():
            totals[key] += value
    return {
        "per_agent": {agent: dict(agg) for agent, agg in per_agent.items()},
        "totals": dict(totals),
    }


@dataclass
class Outcome:
    """Where a session stands after a call to :class:`ResearchSession`."""

    thread_id: str
    paused: bool
    pending: dict[str, Any] | None = None  # what the human is asked to approve
    final: dict[str, Any] | None = None
    steps: list[StepRecord] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def metrics(self) -> dict[str, Any]:
        """Per-agent and total time, tokens and cost."""
        return summarize_steps(self.steps)


class ResearchSession:
    """Run research threads with a persistent checkpointer and the dashboard trace.

    With ``db_path`` the state of every thread is stored in SQLite, so a paused
    (or crashed) session can be resumed later by a new process with the same
    ``thread_id``. Without it an in-memory checkpointer is used.
    """

    def __init__(
        self,
        llm: ChatLLM,
        tools: Toolbox,
        *,
        db_path: str | Path | None = None,
        trace_path: str | Path | None = None,
        config: ResearchConfig | None = None,
        trace: Trace | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.config = config or ResearchConfig()
        self.trace = trace or Trace(trace_path)
        self._conn: sqlite3.Connection | None = None
        saver: BaseCheckpointSaver[Any]
        if db_path:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            saver = SqliteSaver(self._conn)
        else:
            saver = InMemorySaver()
        self.graph = build_research_graph(
            llm, tools, self.trace, self.config, checkpointer=saver, retriever=retriever
        )

    def close(self) -> None:
        """Close the SQLite connection, if any."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> ResearchSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @staticmethod
    def _config(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}

    def start(
        self,
        question: str,
        *,
        thread_id: str,
        kind: str = "answer",
        language: str = "English",
        seed_urls: list[str] | None = None,
    ) -> Outcome:
        """Begin a new thread; returns paused at the approval step unless auto-approved."""
        if not question.strip():
            raise ValueError("question must be a non-empty string")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if self.graph.get_state(self._config(thread_id)).values:
            raise ValueError(f"thread {thread_id!r} already exists; resume it instead")
        state = {
            "question": question.strip(),
            "kind": kind,
            "language": language,
            "seed_urls": list(seed_urls or []),
        }
        return self._run(state, thread_id)

    def resume(self, thread_id: str, *, approved: bool, feedback: str = "") -> Outcome:
        """Answer the pending approval of ``thread_id`` and continue the run."""
        pending = self.status(thread_id)
        if not pending.paused:
            raise ValueError(f"thread {thread_id!r} is not waiting for approval")
        if not self.trace.events:  # new process: keep the history saved before the pause
            self.trace.load()
        return self._run(Command(resume={"approved": approved, "feedback": feedback}), thread_id)

    def status(self, thread_id: str) -> Outcome:
        """Return the current state of ``thread_id`` without running anything."""
        snapshot = self.graph.get_state(self._config(thread_id))
        if not snapshot.values:
            raise ValueError(f"unknown thread {thread_id!r}")
        return self._outcome(thread_id, snapshot, 0.0)

    def _run(self, payload: Any, thread_id: str) -> Outcome:
        config = self._config(thread_id)
        start = time.perf_counter()
        try:
            self.graph.invoke(payload, config=config)
        finally:
            self.trace.save()
        return self._outcome(thread_id, self.graph.get_state(config), time.perf_counter() - start)

    @staticmethod
    def _outcome(thread_id: str, snapshot: Any, seconds: float) -> Outcome:
        values = snapshot.values
        interrupts = [i for task in snapshot.tasks for i in task.interrupts]
        return Outcome(
            thread_id=thread_id,
            paused=bool(interrupts),
            pending=interrupts[0].value if interrupts else None,
            final=values.get("final"),
            steps=list(values.get("steps", [])),
            seconds=seconds,
        )
