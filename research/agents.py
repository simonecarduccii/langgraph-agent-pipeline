"""The four research agents: prompts, parsing and per-step metering.

Each prompt starts with ``ROLE: <agent>`` so traces and the offline scripted
model can tell the agents apart. All answers are requested as JSON objects
(Ollama JSON mode) and every parser has a conservative fallback.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from research.llm import ChatLLM, Completion, parse_json_object, reference_cost
from research.retrieval import LexicalRetriever, Retriever
from research.state import Claim, Note, Source, StepRecord
from research.text import Passage, passages
from research.verifier import Check, check_claim, make_check

RESEARCHER_PROMPT = """ROLE: researcher
You plan searches in an encyclopedia for a research question. Propose at most {k} \
search queries. A good query is the exact name of one article: a person, work, \
place, organisation or event named in the question or in the notes (for example \
"Leonardo da Vinci", "Mona Lisa", "Louvre"), or a few keywords that describe \
the unknown entity. Never write a full question.
Question: {question}
{context}Reply only with JSON: {{"queries": ["...", "..."]}}"""

ANALYST_PROMPT = """ROLE: analyst
You extract facts for a research question from numbered passages. Use ONLY the \
passages. Give at most 6 facts, each one short sentence (under 25 words) that \
names its subject, and cite the passage source ids (like "S2"). Keep only facts \
that help answer the question. If the passages do not contain everything needed \
to answer, set "missing" to the name of the person, work or thing that still has \
to be looked up (a short search query); otherwise set it to "".
Question: {question}
{known}Passages:
{passages}
Reply only with JSON: {{"facts": [{{"fact": "...", "sources": ["S1"]}}], "missing": ""}}"""

WRITER_TASKS = {
    "answer": (
        "Explain the answer in 1 to 4 short sentences, one fact per sentence, following "
        'the reasoning steps. Then give the shortest possible final answer in "answer" '
        "(a name, date, number, or yes/no), with no explanation."
    ),
    "article": (
        "Write a short article draft (5 to 8 sentences) for Bohème, a magazine about "
        "culture and the arts: flowing prose for a general reader, without starting every "
        "sentence with the same name; one fact per sentence. Put a one-line headline in "
        '"answer" and a one-sentence subtitle in "subtitle"; both must only use facts that '
        "your sentences state."
    ),
}

WRITER_PROMPT = """ROLE: writer
You write from verified research notes. Language: {language}.
{task}
Every sentence must state a fact about the subject (never about the notes or \
sources themselves) and cite, in "sources", the ids of the sources that state it. \
Do not add any fact that is not in the notes or passages. If they are not enough, \
give your best supported answer.
Question: {question}
Notes:
{notes}
Passages:
{passages}
{feedback}Reply only with JSON: \
{{"answer": "...",{subtitle} "sentences": [{{"text": "...", "sources": ["S1"]}}]}}"""

WRITER_FEEDBACK = """A fact checker rejected these parts of your previous draft:
{items}
Rewrite the draft: fix them using only the passages, or remove them.
"""

_SOURCE_ID = re.compile(r"S\d+")
_CITATION = re.compile(r"\s*\[S\d+(?:[^\]]*)\]")


@dataclass
class Meter:
    """Accumulates time, tool time, LLM calls and tokens for one agent step."""

    agent: str
    llm: ChatLLM
    reference: str
    start: float = field(default_factory=time.perf_counter)
    tool_seconds: float = 0.0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def ask(self, prompt: str, max_tokens: int) -> Completion:
        """Call the model in JSON mode and count its usage."""
        completion = self.llm.generate(prompt, max_tokens=max_tokens, json_mode=True)
        self.calls += 1
        self.prompt_tokens += completion.prompt_tokens
        self.completion_tokens += completion.completion_tokens
        return completion

    @contextmanager
    def tool(self) -> Iterator[None]:
        """Time a block of tool (network) work."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.tool_seconds += time.perf_counter() - start

    def record(self) -> StepRecord:
        """Freeze the measurements into a :class:`StepRecord`."""
        return StepRecord(
            agent=self.agent,
            seconds=round(time.perf_counter() - self.start, 3),
            tool_seconds=round(self.tool_seconds, 3),
            llm_calls=self.calls,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            cost_usd=0.0,
            reference_cost_usd=reference_cost(
                self.prompt_tokens, self.completion_tokens, self.reference
            ),
        )


def describe(step: StepRecord, reference: str) -> str:
    """Short metrics suffix for trace details."""
    return (
        f"[{step['seconds']:.1f}s, {step['llm_calls']} LLM calls, "
        f"{step['prompt_tokens']}+{step['completion_tokens']} tok, "
        f"${step['cost_usd']:.2f} local, ${step['reference_cost_usd']:.4f} at {reference} prices]"
    )


def source_ids(value: Any, valid: set[str]) -> list[str]:
    """Extract known source ids (``S3``, ``S3 §1``, ``[S3]``...) from a model value."""
    items = value if isinstance(value, list) else [value]
    found: list[str] = []
    for item in items:
        for sid in _SOURCE_ID.findall(str(item)):
            if sid in valid and sid not in found:
                found.append(sid)
    return found


def all_passages(sources: list[Source]) -> list[Passage]:
    """Every passage of every source."""
    return [p for source in sources for p in passages(source)]


def format_passages(selected: list[Passage]) -> str:
    """Render passages as ``[S1 §0] text`` lines."""
    return "\n".join(f"[{p.label}] {p.text}" for p in selected) or "(none)"


def plan_queries(meter: Meter, question: str, context: str, k: int) -> list[str]:
    """Ask the researcher model for up to ``k`` queries; fall back to the raw text."""
    answer = meter.ask(RESEARCHER_PROMPT.format(k=k, question=question, context=context), 96)
    data = parse_json_object(answer.text) or {}
    raw = data.get("queries", [])
    queries = (
        [" ".join(str(q).split()) for q in raw if str(q).strip()] if isinstance(raw, list) else []
    )
    return queries[:k]


def analyse(
    meter: Meter, question: str, notes: list[Note], selected: list[Passage], valid: set[str]
) -> tuple[list[Note], str]:
    """Return new facts (with valid citations only) and what is still missing."""
    known = ""
    if notes:
        known = "Facts found so far:\n" + "\n".join(f"- {n['fact']}" for n in notes) + "\n"
    prompt = ANALYST_PROMPT.format(
        question=question, known=known, passages=format_passages(selected)
    )
    data = parse_json_object(meter.ask(prompt, 700).text) or {}
    facts: list[Note] = []
    raw = data.get("facts", [])
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not str(item.get("fact", "")).strip():
            continue
        cited = source_ids(item.get("sources", []), valid)
        if cited:
            facts.append(Note(fact=str(item["fact"]).strip(), sources=cited))
    missing = str(data.get("missing") or "").strip()
    return facts, missing


def write(
    meter: Meter,
    *,
    question: str,
    kind: str,
    language: str,
    notes: list[Note],
    selected: list[Passage],
    valid: set[str],
    feedback: str = "",
) -> tuple[str, list[Claim]]:
    """Draft the text; return the short answer (or headline) and the cited claims."""
    note_lines = "\n".join(f"- {n['fact']} [{', '.join(n['sources'])}]" for n in notes)
    prompt = WRITER_PROMPT.format(
        language=language,
        task=WRITER_TASKS[kind],
        question=question,
        notes=note_lines or "(none)",
        passages=format_passages(selected),
        feedback=feedback,
        subtitle=' "subtitle": "...",' if kind == "article" else "",
    )
    data = parse_json_object(meter.ask(prompt, 600).text) or {}
    claims: list[Claim] = []
    raw = data.get("sentences", [])
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and str(item.get("text", "")).strip():
            claims.append(
                Claim(
                    id=len(claims),
                    text=_CITATION.sub("", str(item["text"])).strip(),
                    sources=source_ids(item.get("sources", []), valid),
                    role="sentence",
                )
            )
    answer = _CITATION.sub("", str(data.get("answer") or "")).strip()
    if kind == "article":
        # headline and subtitle are checked like sentences, against every cited source
        cited = list(dict.fromkeys(s for c in claims for s in c["sources"]))
        subtitle = _CITATION.sub("", str(data.get("subtitle") or "")).strip()
        for role, text in (("headline", answer), ("subtitle", subtitle)):
            if text:
                claims.append(Claim(id=len(claims), text=text, sources=cited, role=role))
    return answer, claims


def verify(
    meter: Meter,
    claim: Claim,
    sources: list[Source],
    *,
    subject: str,
    language: str = "English",
    retriever: Retriever | None = None,
) -> Check:
    """Two-stage check of one claim against the sources it cites (see :mod:`research.verifier`)."""
    cited = [s for s in sources if s["id"] in claim["sources"]]
    if not cited:
        return make_check("no_source", "anchors", language=language)
    picker = retriever or LexicalRetriever()
    evidence = picker.rank(claim["text"], all_passages(cited), top=4)
    return check_claim(
        meter,
        claim["text"],
        evidence=format_passages(evidence),
        full_text="\n".join(s["text"] for s in cited),
        subject=subject,
        language=language,
        strict=all(source_language(s["url"]) == language_code(language) for s in cited),
    )


LANGUAGE_CODES = {"english": "en", "italian": "it", "italiano": "it", "inglese": "en"}


def language_code(language: str) -> str:
    """``"Italian"`` -> ``"it"``; unknown names map to their first two letters."""
    return LANGUAGE_CODES.get(language.lower(), language.lower()[:2])


def source_language(url: str) -> str:
    """Language edition of a Wikipedia URL (``it.wikipedia.org`` -> ``it``), else ``""``."""
    host = url.split("/")[2] if url.count("/") >= 2 else ""
    return host.split(".")[0] if host.endswith("wikipedia.org") else ""


def render(claims: list[Claim]) -> str:
    """Join the body sentences into text with ``[S1]`` citation markers."""
    body = [c for c in claims if c.get("role", "sentence") == "sentence"]
    return " ".join(f"{c['text']} [{', '.join(c['sources'])}]" for c in body)
