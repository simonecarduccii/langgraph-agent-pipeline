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

MIN_OUTPUT_CHARS = 10
TRUNCATION_MARKER = "FAIL_DEMO"


@dataclass(frozen=True)
class Verdict:
    """A judge decision."""

    score: int
    reason: str


def precheck(output: str) -> Verdict | None:
    """Reject outputs that no model could rescue, without spending an LLM call.

    Returns a failing verdict for empty, too short or explicitly truncated
    output, and ``None`` when the output needs a real review.
    """
    text = output.strip()
    if not text:
        return Verdict(0, "Output is empty")
    if text.startswith(TRUNCATION_MARKER) or len(text) < MIN_OUTPUT_CHARS:
        return Verdict(2, "Output is truncated or incomplete")
    return None


def heuristic_verdict(output: str) -> Verdict:
    """Rule-based scoring used by the fake model and as a fallback."""
    return precheck(output) or Verdict(8, "Output addresses the task")


def parse_verdict(text: str) -> Verdict | None:
    """Parse ``{"score": n, "reason": s}`` from a model answer, clamping to 0-10."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        score = round(float(data["score"]))
    except (ValueError, KeyError, TypeError, OverflowError):
        return None
    reason = str(data.get("reason", "")).strip() or "n/a"
    return Verdict(max(0, min(10, score)), reason)


def judge(llm: LLM, task: str, output: str) -> Verdict:
    """Score ``output``: cheap pre-check first, then the model, heuristic on bad answers."""
    early = precheck(output)
    if early is not None:
        return Verdict(early.score, f"(pre-check) {early.reason}")
    try:
        answer = llm.complete(JUDGE_PROMPT.format(task=task, output=output), role="judge")
    except Exception:  # noqa: BLE001 - fault boundary: a judge outage must not crash the run
        answer = ""
    verdict = parse_verdict(answer)
    if verdict is None:
        fallback = heuristic_verdict(output)
        return Verdict(fallback.score, f"(heuristic) {fallback.reason}")
    return verdict
