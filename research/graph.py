"""LangGraph wiring of the research pipeline.

::

    START -> researcher -> analyst --(missing facts, hops left)--> researcher
                              |
                              v
                          approval  (interrupt: a human approves the notes, or sends
                              |      feedback that goes back to the researcher)
                              v
                           writer --Send x claims--> verify --> verdict (deferred fan-in)
                              ^                                    |
                              +---- unsupported claims, rounds left +--> finalize -> END

Persistence comes from the checkpointer passed to :func:`build_research_graph`
(SQLite for real sessions), which is also what makes ``interrupt`` resumable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send, interrupt

from pipeline.trace import Trace
from research.agents import (
    WRITER_FEEDBACK,
    Meter,
    all_passages,
    analyse,
    describe,
    plan_queries,
    render,
    verify,
    write,
)
from research.http import FetchError
from research.llm import DEFAULT_REFERENCE, ChatLLM
from research.retrieval import LexicalRetriever, Retriever
from research.state import ClaimVerdict, Note, ResearchState, Source, VerifyInput
from research.tools import Toolbox
from research.verifier import make_check

ResearchGraph = CompiledStateGraph[ResearchState, None, ResearchState, ResearchState]


@dataclass(frozen=True)
class ResearchConfig:
    """Budgets and switches of one research graph."""

    max_hops: int = 2  # research rounds after the first one
    queries_per_hop: int = 3
    results_per_query: int = 2
    max_sources: int = 12
    analyst_passages: int = 8
    writer_passages: int = 6
    max_revisions: int = 2
    auto_approve: bool = False
    reference: str = DEFAULT_REFERENCE


def _ranking_query(state: ResearchState) -> str:
    return " ".join([state["question"], state.get("missing", ""), *state.get("queries", [])])


def build_research_graph(  # noqa: PLR0915 - nodes are closures over shared deps
    llm: ChatLLM,
    tools: Toolbox,
    trace: Trace,
    config: ResearchConfig | None = None,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    retriever: Retriever | None = None,
) -> ResearchGraph:
    """Compile the researcher -> analyst -> approval -> writer <-> verifier graph."""
    cfg = config or ResearchConfig()
    picker: Retriever = retriever or LexicalRetriever()
    rank = picker.rank

    def meter(agent: str) -> Meter:
        return Meter(agent, llm, cfg.reference)

    def researcher(state: ResearchState) -> dict[str, Any]:
        m = meter("researcher")
        sources: list[Source] = list(state.get("sources", []))
        hop = state.get("hops", 0)
        trace.emit("lavoro_avviato", "researcher", f"hop {hop + 1}: {state['question']}")
        new: list[Source] = []
        if hop == 0:
            for url in state.get("seed_urls", []):
                try:
                    with m.tool():
                        new.append(tools.read(url))
                except FetchError as exc:
                    trace.emit("fallimento", "researcher", f"read {url}: {exc}")
        context = ""
        done = state.get("queries", [])
        if done:
            context += "Already searched: " + "; ".join(done) + "\n"
        need = state.get("human_feedback") or state.get("missing")
        if need:
            context += f"Still needed: {need}\n"
        queries = plan_queries(m, state["question"], context, cfg.queries_per_hop)
        queries = [q for q in queries if q not in done] or [need or state["question"]]
        trace.emit("piano", "researcher", "queries: " + " | ".join(queries))
        seen = {s["url"] for s in sources}
        for query in queries:
            try:
                with m.tool():
                    found = tools.search(query, cfg.results_per_query)
            except FetchError as exc:
                trace.emit("fallimento", "researcher", f"search {query!r}: {exc}")
                continue
            new.extend(found)
        for source in new:
            if source["url"] not in seen and len(sources) < cfg.max_sources:
                seen.add(source["url"])
                sources.append({**source, "id": f"S{len(sources) + 1}"})
        step = m.record()
        added = [f"{s['id']} {s['title']}" for s in sources[len(state.get("sources", [])) :]]
        trace.emit(
            "output",
            "researcher",
            f"{len(added)} new sources: {', '.join(added) or 'none'} "
            + describe(step, cfg.reference),
        )
        return {
            "queries": [*done, *queries],
            "sources": sources,
            "hops": hop + 1,
            "missing": "",
            "human_feedback": "",
            "steps": [step],
        }

    def analyst(state: ResearchState) -> Command[Literal["researcher", "approval"]]:
        m = meter("analyst")
        trace.emit("lavoro_avviato", "analyst", f"{len(state['sources'])} sources")
        selected = rank(_ranking_query(state), all_passages(state["sources"]), cfg.analyst_passages)
        valid = {s["id"] for s in state["sources"]}
        notes: list[Note] = list(state.get("notes", []))
        try:
            facts, missing = analyse(m, state["question"], notes, selected, valid)
        except Exception as exc:  # noqa: BLE001 - fault boundary: keep earlier notes
            trace.emit("fallimento", "analyst", f"{type(exc).__name__}: {exc}")
            facts, missing = [], ""
        known = {n["fact"] for n in notes}
        notes.extend(f for f in facts if f["fact"] not in known)
        step = m.record()
        trace.emit(
            "output",
            "analyst",
            f"{len(facts)} facts; missing: {missing or 'nothing'} {describe(step, cfg.reference)}",
        )
        if not notes and not missing:
            missing = state["question"]  # nothing usable found: search again
        update: dict[str, Any] = {"notes": notes, "missing": missing, "steps": [step]}
        if missing and state.get("hops", 0) <= cfg.max_hops:
            trace.emit("retry", "analyst", f"back to researcher for: {missing}")
            return Command(update=update, goto="researcher")
        return Command(update=update, goto="approval")

    def approval(state: ResearchState) -> Command[Literal["researcher", "writer", "finalize"]]:
        if cfg.auto_approve:
            decision: Any = {"approved": True, "feedback": ""}
        else:
            decision = interrupt(
                {
                    "question": state["question"],
                    "notes": state.get("notes", []),
                    "sources": [
                        {"id": s["id"], "title": s["title"], "url": s["url"]}
                        for s in state["sources"]
                    ],
                }
            )
        if not isinstance(decision, dict):
            decision = {"approved": bool(decision), "feedback": ""}
        feedback = str(decision.get("feedback") or "").strip()
        if decision.get("approved"):
            trace.emit("output", "human", "notes approved: writing the draft")
            return Command(update={"approved": True}, goto="writer")
        if feedback:
            trace.emit("retry", "human", f"more research requested: {feedback}")
            return Command(update={"human_feedback": feedback}, goto="researcher")
        trace.emit("fallimento", "human", "draft rejected; stopping")
        return Command(update={"approved": False}, goto="finalize")

    def writer(state: ResearchState) -> Command[Any]:
        m = meter("writer")
        revision = state.get("revision", 0)
        trace.emit("lavoro_avviato", "writer", f"draft {revision + 1}")
        selected = rank(_ranking_query(state), all_passages(state["sources"]), cfg.writer_passages)
        try:
            answer, claims = write(
                m,
                question=state["question"],
                kind=state.get("kind", "answer"),
                language=state.get("language", "English"),
                notes=state.get("notes", []),
                selected=selected,
                valid={s["id"] for s in state["sources"]},
                feedback=state.get("writer_feedback", ""),
            )
        except Exception as exc:  # noqa: BLE001 - fault boundary: an empty draft fails verification
            trace.emit("fallimento", "writer", f"{type(exc).__name__}: {exc}")
            answer, claims = "", []
        step = m.record()
        trace.emit(
            "output", "writer", f"{answer} | {render(claims)} {describe(step, cfg.reference)}"
        )
        update = {"answer": answer, "claims": claims, "steps": [step]}
        if not claims:
            return Command(update=update, goto="verdict")
        sends = [
            Send(
                "verify",
                VerifyInput(
                    round=revision,
                    claim=claim,
                    sources=[s for s in state["sources"] if s["id"] in claim["sources"]],
                    language=state.get("language", "English"),
                    subject=state["question"],
                ),
            )
            for claim in claims
        ]
        return Command(update=update, goto=sends)

    def verify_node(inp: VerifyInput) -> dict[str, Any]:
        m = meter("verifier")
        claim = inp["claim"]
        try:
            check = verify(
                m,
                claim,
                inp["sources"],
                subject=inp["subject"],
                language=inp["language"],
                retriever=picker,
            )
        except Exception as exc:  # noqa: BLE001 - fault boundary: unverifiable means unsupported
            check = make_check(
                "error", "llm", detail=f"{type(exc).__name__}: {exc}", language=inp["language"]
            )
        supported, reason = check.supported, check.reason
        step = m.record()
        trace.emit(
            "output",
            "verifier",
            f"claim {claim['id']} {'SUPPORTED' if supported else 'UNSUPPORTED'}: "
            f"{claim['text']} ({reason}) {describe(step, cfg.reference)}",
        )
        verdict = ClaimVerdict(
            round=inp["round"],
            claim_id=claim["id"],
            supported=supported,
            reason=reason,
            stage=check.stage,
        )
        return {"verdicts": [verdict], "steps": [step]}

    def verdict(state: ResearchState) -> Command[Literal["writer", "finalize"]]:
        revision = state.get("revision", 0)
        current = [v for v in state.get("verdicts", []) if v["round"] == revision]
        claims = state.get("claims", [])
        bad = [v for v in current if not v["supported"]]
        score = round(10 * (len(claims) - len(bad)) / len(claims), 1) if claims else 0.0
        trace.emit(
            "voto_giudice",
            "verifier",
            f"draft {revision + 1}: {len(claims) - len(bad)}/{len(claims)} claims supported",
            score,
        )
        if (bad or not claims) and revision < cfg.max_revisions:
            texts = {c["id"]: c["text"] for c in claims}
            items = "\n".join(f'- "{texts[v["claim_id"]]}": {v["reason"]}' for v in bad)
            feedback = items or "- the draft was empty or had no cited sentences"
            trace.emit("retry", "verifier", f"{len(bad)} unsupported claims; back to the writer")
            return Command(
                update={
                    "revision": revision + 1,
                    "writer_feedback": WRITER_FEEDBACK.format(items=feedback),
                },
                goto="writer",
            )
        return Command(goto="finalize")

    def finalize(state: ResearchState) -> dict[str, Any]:
        if state.get("approved") is False:
            return {"final": {"status": "rejected", "answer": "", "text": "", "references": []}}
        revision = state.get("revision", 0)
        verdicts = {v["claim_id"]: v for v in state.get("verdicts", []) if v["round"] == revision}
        claims = state.get("claims", [])
        passed = [c for c in claims if c["id"] in verdicts and verdicts[c["id"]]["supported"]]
        kept = [c for c in passed if c.get("role", "sentence") == "sentence"]
        dropped = [c for c in claims if c not in passed]
        by_role = {c.get("role"): c for c in passed}
        headline = [c for c in claims if c.get("role") == "headline"]
        # an article's headline is shown only if verified; a short answer is kept as is
        answer = state.get("answer", "")
        if headline and "headline" not in by_role:
            answer = ""
        for claim in dropped:
            trace.emit("fallimento", "verifier", f"dropped unsupported claim: {claim['text']}")
        cited = {sid for c in kept for sid in c["sources"]}
        references = [
            {"id": s["id"], "title": s["title"], "url": s["url"]}
            for s in state["sources"]
            if s["id"] in cited
        ]
        status = (
            "verified" if kept and not dropped else "partially_verified" if kept else "unverified"
        )
        final = {
            "status": status,
            "answer": answer,
            "subtitle": by_role["subtitle"]["text"] if "subtitle" in by_role else "",
            "text": render(kept),
            "claims": kept,
            "dropped": dropped,
            "references": references,
            "revisions": revision,
            "all_references": [
                {"id": s["id"], "title": s["title"], "url": s["url"]}
                for s in state["sources"]
                if any(s["id"] in c["sources"] for c in claims)
            ],
            "checks": [
                {
                    "text": c["text"],
                    "sources": c["sources"],
                    "role": c.get("role", "sentence"),
                    "supported": c in passed,
                    "reason": verdicts[c["id"]]["reason"] if c["id"] in verdicts else "not checked",
                    "stage": verdicts[c["id"]]["stage"] if c["id"] in verdicts else "",
                }
                for c in claims
            ],
        }
        trace.emit("output", "finalize", f"{status}: {final['answer']} | {final['text']}")
        return {"final": final}

    graph = StateGraph(ResearchState)
    graph.add_node("researcher", researcher)
    graph.add_node("analyst", analyst)
    graph.add_node("approval", approval)
    graph.add_node("writer", writer)
    graph.add_node("verify", verify_node)  # type: ignore[arg-type]
    graph.add_node("verdict", verdict, defer=True)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("verify", "verdict")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
