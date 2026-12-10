"""Benchmark core: run the pipeline on fixed goals and aggregate the metrics.

Metrics, per scenario:

* ``acceptance``: jobs accepted by the judge / total jobs (judge success rate);
* ``seconds_per_goal``: mean wall time of one pipeline run (one goal = one task);
* ``retries_per_goal``: mean number of ``retry`` events per goal.
"""

from __future__ import annotations

import statistics
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pipeline import Pipeline
from pipeline.llm import LLM

# Fixed evaluation set; do not edit, results are compared across versions.
GOALS: tuple[str, ...] = (
    "Plan a community vegetable garden",
    "Explain how home solar panels work",
    "Improve onboarding for new engineers",
    "Design a four-week study schedule",
    "Reduce household food waste",
)


@dataclass(frozen=True)
class Metrics:
    """Aggregate result of one scenario."""

    acceptance: float
    seconds_per_goal: float
    retries_per_goal: float
    jobs: int
    runs: int

    def as_dict(self) -> dict[str, Any]:
        """Return a rounded, JSON-friendly view."""
        data = asdict(self)
        data["acceptance"] = round(self.acceptance, 4)
        data["seconds_per_goal"] = round(self.seconds_per_goal, 3)
        data["retries_per_goal"] = round(self.retries_per_goal, 3)
        return data


def evaluate(
    make_llm: Callable[[], LLM],
    *,
    goals: Sequence[str] = GOALS,
    fail_demo: bool = False,
    max_concurrency: int | None = None,
    repeats: int = 1,
    on_run: Callable[[str, float, int, int], None] | None = None,
) -> Metrics:
    """Run every goal ``repeats`` times with a fresh model and pipeline each time."""
    if repeats < 1 or not goals:
        raise ValueError("need at least one goal and one repeat")
    jobs = accepted = retries = 0
    seconds: list[float] = []
    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(repeats):
            for i, goal in enumerate(goals):
                pipeline = Pipeline(
                    make_llm(),
                    fail_demo=fail_demo,
                    max_concurrency=max_concurrency,
                    trace_path=Path(tmp) / f"trace-{rep}-{i}.json",
                )
                run = pipeline.run(goal)
                seconds.append(run.seconds)
                jobs += len(run.results)
                accepted += run.accepted
                retries += pipeline.trace.count("retry")
                if on_run is not None:
                    on_run(goal, run.seconds, run.accepted, len(run.results))
    return Metrics(
        acceptance=accepted / jobs,
        seconds_per_goal=statistics.mean(seconds),
        retries_per_goal=retries / len(seconds),
        jobs=jobs,
        runs=len(seconds),
    )
