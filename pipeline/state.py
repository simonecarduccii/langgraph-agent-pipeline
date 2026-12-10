"""Typed state shared by the graph nodes.

Only ``results`` is written by parallel branches, so it is the only key that
needs a reducer (``operator.add`` concatenates the per-branch lists). Branch-local
data (the job being worked on, its attempt number, its output) travels inside
``Send`` payloads instead of the shared state, which avoids concurrent writes.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class Job(TypedDict):
    """One unit of work produced by the planner."""

    id: int
    description: str


class WorkerInput(TypedDict):
    """Payload sent to a worker branch."""

    goal: str
    job: Job
    attempt: int
    feedback: str  # judge's reason for rejecting the previous attempt ("" on attempt 0)


class JudgeInput(WorkerInput):
    """Payload sent from a worker to the judge."""

    output: str
    error: str | None


class JobResult(TypedDict):
    """Final outcome of one job after judging and retries."""

    job_id: int
    description: str
    output: str
    score: int
    reason: str
    attempts: int
    accepted: bool


class PipelineState(TypedDict, total=False):
    """Graph-level state."""

    goal: str
    jobs: list[Job]
    results: Annotated[list[JobResult], operator.add]
    final: str
