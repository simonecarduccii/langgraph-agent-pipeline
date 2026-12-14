"""Baseline: one agent, one search round, one answer, no verification.

It uses the same model, the same tools and the same retrieval budget for the
first round as the multi-agent graph, but has no analyst, no follow-up hops and
no verifier: whatever it writes, with whatever citations, is the final answer.
"""

from __future__ import annotations

import time
from typing import Any

from pipeline.trace import Trace
from research.agents import Meter, all_passages, describe, plan_queries, render, write
from research.graph import ResearchConfig
from research.http import FetchError
from research.llm import ChatLLM
from research.retrieval import LexicalRetriever, Retriever
from research.state import Source
from research.tools import Toolbox


def run_baseline(
    question: str,
    llm: ChatLLM,
    tools: Toolbox,
    trace: Trace,
    config: ResearchConfig | None = None,
    *,
    kind: str = "answer",
    language: str = "English",
    retriever: Retriever | None = None,
) -> dict[str, Any]:
    """Answer ``question`` as a single agent; returns the same shape as the graph's final."""
    cfg = config or ResearchConfig()
    m = Meter("single-agent", llm, cfg.reference)
    start = time.perf_counter()
    trace.emit("lavoro_avviato", "single-agent", question)
    queries = plan_queries(m, question, "", cfg.queries_per_hop) or [question]
    trace.emit("piano", "single-agent", "queries: " + " | ".join(queries))
    sources: list[Source] = []
    seen: set[str] = set()
    for query in queries:
        try:
            with m.tool():
                found = tools.search(query, cfg.results_per_query)
        except FetchError as exc:
            trace.emit("fallimento", "single-agent", f"search {query!r}: {exc}")
            continue
        for source in found:
            if source["url"] not in seen and len(sources) < cfg.max_sources:
                seen.add(source["url"])
                sources.append({**source, "id": f"S{len(sources) + 1}"})
    selected = (retriever or LexicalRetriever()).rank(
        " ".join([question, *queries]), all_passages(sources), cfg.analyst_passages
    )
    answer, claims = write(
        m,
        question=question,
        kind=kind,
        language=language,
        notes=[],
        selected=selected,
        valid={s["id"] for s in sources},
    )
    step = m.record()
    trace.emit(
        "output", "single-agent", f"{answer} | {render(claims)} {describe(step, cfg.reference)}"
    )
    cited = {sid for c in claims for sid in c["sources"]}
    return {
        "status": "unverified",
        "answer": answer,
        "text": render(claims),
        "claims": claims,
        "dropped": [],
        "references": [
            {"id": s["id"], "title": s["title"], "url": s["url"]}
            for s in sources
            if s["id"] in cited
        ],
        "revisions": 0,
        "steps": [step],
        "seconds": time.perf_counter() - start,
    }
