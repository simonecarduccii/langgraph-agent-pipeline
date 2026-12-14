"""Typed state of the research graph.

Everything in it is plain JSON-compatible data, so the SQLite checkpointer can
persist it and a session can resume in another process. Two keys are written
by parallel branches and therefore have reducers: ``verdicts`` (the verifier
fans out one branch per claim) and ``steps`` (per-step metrics from every node).
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class Source(TypedDict):
    """A document the agents may cite, e.g. ``S3``."""

    id: str
    title: str
    url: str
    origin: str  # wikipedia | wikidata | arxiv | web
    text: str


class Note(TypedDict):
    """A fact the analyst extracted, with the ids of the sources that state it."""

    fact: str
    sources: list[str]


class Claim(TypedDict):
    """One sentence of the draft with its citations."""

    id: int
    text: str
    sources: list[str]
    role: str  # "sentence", or "headline" / "subtitle" of an article


class ClaimVerdict(TypedDict):
    """The verifier's decision on one claim in one revision round."""

    round: int
    claim_id: int
    supported: bool
    reason: str
    stage: str  # "anchors" (rejected without an LLM call) or "llm"


class StepRecord(TypedDict):
    """Cost of one agent step: wall time, tool time, LLM calls and tokens."""

    agent: str
    seconds: float
    tool_seconds: float
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float  # actual cost: 0 for a local model
    reference_cost_usd: float  # same tokens at reference API prices


class VerifyInput(TypedDict):
    """Payload of one verifier branch."""

    round: int
    claim: Claim
    sources: list[Source]
    language: str
    subject: str


class ResearchState(TypedDict, total=False):
    """Graph-level state."""

    question: str
    kind: str  # "answer" (short factual answer) or "article" (Bohème draft)
    language: str
    seed_urls: list[str]
    queries: list[str]
    sources: list[Source]
    notes: list[Note]
    missing: str
    hops: int
    human_feedback: str
    approved: bool
    answer: str
    claims: list[Claim]
    revision: int
    verdicts: Annotated[list[ClaimVerdict], operator.add]
    writer_feedback: str
    final: dict[str, object]
    steps: Annotated[list[StepRecord], operator.add]
