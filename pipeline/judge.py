"""Judge: score a worker output from 0 to 10 with a short reason."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pipeline.llm import LLM

JUDGE_PROMPT = """You are a strict reviewer. Score how well the output completes \
the task, from 0 (useless) to 10 (excellent). Reply only with JSON: \
{{"score": <int>, "reason": "<one sentence>"}}
Task: {task}
Output:
{output}"""


@dataclass(frozen=True)
class Verdict:
    """A judge decision."""

    score: int
    reason: str


def heuristic_verdict(output: str) -> Verdict:
    """Rule-based scoring used by the fake model and as a fallback."""
    text = output.strip()
    if not text:
        return Verdict(0, "Output is empty")
    if text.startswith("FAIL_DEMO") or len(text) < 10:
        return Verdict(2, "Output is truncated or incomplete")
    return Verdict(8, "Output addresses the task")


def parse_verdict(text: str) -> Verdict | None:
    """Parse ``{"score": n, "reason": s}`` from a model answer, clamping to 0-10."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        score = int(round(float(data["score"])))
    except (ValueError, KeyError, TypeError):
        return None
    return Verdict(max(0, min(10, score)), str(data.get("reason", "")).strip() or "n/a")


def judge(llm: LLM, task: str, output: str) -> Verdict:
    """Score ``output`` with the model; empty output or bad answers use the heuristic."""
    if not output.strip():
        return heuristic_verdict(output)
    try:
        verdict = parse_verdict(llm.complete(JUDGE_PROMPT.format(task=task, output=output),
                                             role="judge"))
    except Exception:  # noqa: BLE001 - a judge outage must not crash the run
        verdict = None
    if verdict is None:
        fallback = heuristic_verdict(output)
        return Verdict(fallback.score, f"(heuristic) {fallback.reason}")
    return verdict
