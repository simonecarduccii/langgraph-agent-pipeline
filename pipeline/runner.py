"""Programmatic entry point: build, run and persist one pipeline execution."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig

from pipeline.graph import build_graph
from pipeline.llm import LLM, FakeLLM
from pipeline.state import JobResult
from pipeline.trace import Trace


@dataclass
class PipelineRun:
    """Outcome of one run."""

    final: str
    results: list[JobResult]
    seconds: float

    @property
    def accepted(self) -> int:
        """Number of jobs the judge accepted."""
        return sum(r["accepted"] for r in self.results)


class Pipeline:
    """Run the agent graph for a goal and write the dashboard trace."""

    def __init__(
        self,
        llm: LLM | None = None,
        *,
        fail_demo: bool = False,
        trace_path: str | Path | None = None,
        max_retries: int = 2,
        num_jobs: int = 3,
        max_concurrency: int | None = None,
    ) -> None:
        self.llm: LLM = llm or FakeLLM()
        self.trace = Trace(trace_path)
        self.max_concurrency = max_concurrency
        self.graph = build_graph(
            self.llm, self.trace, fail_demo=fail_demo, max_retries=max_retries, num_jobs=num_jobs
        )

    @property
    def events(self) -> list[dict[str, Any]]:
        """Trace events recorded so far."""
        return self.trace.events

    def run(self, goal: str) -> PipelineRun:
        """Execute the graph; the trace is saved even if the run fails."""
        if not goal.strip():
            raise ValueError("goal must be a non-empty string")
        config: RunnableConfig = {}
        if self.max_concurrency:
            config["max_concurrency"] = self.max_concurrency
        start = time.perf_counter()
        try:
            state = self.graph.invoke({"goal": goal}, config=config)
        finally:
            self.trace.save()
        return PipelineRun(
            final=state["final"], results=state["results"], seconds=time.perf_counter() - start
        )
