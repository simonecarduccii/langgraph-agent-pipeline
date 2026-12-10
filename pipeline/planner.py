"""Planner: split a goal into independent jobs."""

from __future__ import annotations

import re

from pipeline.llm import LLM
from pipeline.state import Job
from pipeline.trace import Trace

PLANNER_PROMPT = """You are a planner. Split the goal into exactly {n} independent \
sub-tasks that can be done in parallel. Answer with a numbered list, one short \
sub-task per line, nothing else.
Goal: {goal}
"""

FALLBACK_TEMPLATES = (
    "Research key facts for: {goal}",
    "Draft recommendations for: {goal}",
    "Identify risks and next steps for: {goal}",
)


def parse_plan(text: str, limit: int) -> list[str]:
    """Extract list items (``1.``, ``2)``, ``-``, ``*``) from the model's answer."""
    items = [
        re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", line).strip()
        for line in text.splitlines()
        if re.match(r"^\s*(?:\d+[.)]|[-*])\s+", line)
    ]
    return [item for item in items if item][:limit]


def plan(goal: str, llm: LLM, trace: Trace, num_jobs: int = 3) -> list[Job]:
    """Ask the model for a plan; fall back to fixed templates if it is unusable."""
    try:
        descriptions = parse_plan(
            llm.complete(PLANNER_PROMPT.format(n=num_jobs, goal=goal), role="planner"), num_jobs
        )
    except Exception as exc:  # noqa: BLE001 - any backend failure means "use fallback"
        trace.emit("fallimento", "planner", f"Planner error, using fallback plan: {exc}")
        descriptions = []
    if len(descriptions) < min(2, num_jobs):  # one item for a multi-job plan is a parse miss
        descriptions = [t.format(goal=goal) for t in FALLBACK_TEMPLATES][:num_jobs]
    jobs: list[Job] = [{"id": i, "description": d} for i, d in enumerate(descriptions)]
    trace.emit("piano", "planner", f"{goal} -> " + " | ".join(job["description"] for job in jobs))
    return jobs
