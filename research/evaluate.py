"""Evaluate the multi-agent research graph against the single-agent baseline.

Metrics per system (HotpotQA subset from :mod:`research.dataset`):

* **EM / F1**: HotpotQA's official answer normalisation.
* **Citation precision**: share of the Wikipedia articles cited in the final text
  that are gold supporting articles of the question; **citation recall**: share
  of gold supporting articles that were cited (both micro-averaged).
* **Supported-claim rate** (graph only): claims kept by the verifier / claims drafted.
* **Time, LLM calls, tokens and cost per step**, actual (0 with Ollama) and at
  reference API prices.

Usage::

    python -m research.dataset                      # once: download the fixed subset
    python -m research.evaluate --split test        # held-out questions, both systems

Per-question details (they contain the dataset's questions) go to ``runs/``,
which is git-ignored; the aggregate summary goes to ``eval/research_results.json``.
Finished questions are skipped on a rerun, so an interrupted evaluation resumes.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pipeline.trace import Trace
from research.baseline import run_baseline
from research.dataset import DEFAULT_PATH, Question, load
from research.graph import ResearchConfig
from research.http import PoliteFetcher
from research.llm import DEFAULT_REFERENCE, ChatLLM, OllamaChat
from research.retrieval import Retriever, make_retriever
from research.runner import ResearchSession, summarize_steps
from research.state import StepRecord
from research.stats import differences, intervals
from research.text import exact_match, f1_score, normalize_answer
from research.tools import Toolbox

SYSTEMS = ("multi_agent", "baseline")
DEFAULT_SUMMARY = Path("eval/research_results.json")
DEFAULT_DETAILS = Path("runs/research_eval_details.json")


def citation_counts(
    cited_titles: Iterable[str], gold_titles: Iterable[str]
) -> tuple[int, int, int, int]:
    """Return (correct citations, citations, gold titles cited, gold titles)."""
    cited = {normalize_answer(t) for t in cited_titles}
    gold = {normalize_answer(t) for t in gold_titles}
    hits = len(cited & gold)
    return hits, len(cited), hits, len(gold)


def score(question: Question, final: dict[str, Any]) -> dict[str, Any]:
    """Answer and citation metrics of one system output."""
    titles = [str(ref["title"]) for ref in final.get("references", [])]
    correct, cited, found, gold = citation_counts(titles, question["supporting_titles"])
    kept = len(final.get("claims", []))
    drafted = kept + len(final.get("dropped", []))
    return {
        "em": float(exact_match(str(final.get("answer", "")), question["answer"])),
        "f1": f1_score(str(final.get("answer", "")), question["answer"]),
        "cite_correct": correct,
        "cite_total": cited,
        "gold_found": found,
        "gold_total": gold,
        "claims_kept": kept,
        "claims_drafted": drafted,
    }


def run_question(
    system: str,
    question: Question,
    *,
    llm: ChatLLM,
    tools: Toolbox,
    trace: Trace,
    config: ResearchConfig,
    retriever: Retriever | None = None,
) -> dict[str, Any]:
    """Run one system on one question and score it."""
    start = time.perf_counter()
    steps: list[StepRecord]
    if system == "multi_agent":
        with ResearchSession(
            llm, tools, config=config, trace=trace, retriever=retriever
        ) as session:
            outcome = session.start(question["question"], thread_id=question["id"])
        final, steps = dict(outcome.final or {}), outcome.steps
    else:
        result = run_baseline(question["question"], llm, tools, trace, config, retriever=retriever)
        steps = result.pop("steps")
        result.pop("seconds")
        final = result
    record = {
        "id": question["id"],
        "system": system,
        "question": question["question"],
        "gold": question["answer"],
        "type": question["type"],
        "answer": final.get("answer", ""),
        "text": final.get("text", ""),
        "references": final.get("references", []),
        "status": final.get("status", ""),
        "seconds": round(time.perf_counter() - start, 3),
        "steps": steps,
    }
    record.update(score(question, final))
    return record


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean metrics of one system over its records."""
    n = len(records)
    if n == 0:
        return {"questions": 0}

    def total(key: str) -> float:
        return sum(float(r[key]) for r in records)

    steps = summarize_steps([s for r in records for s in r["steps"]])
    per_agent = {
        agent: {key: round(value / n, 5) for key, value in agg.items()}
        for agent, agg in steps["per_agent"].items()
    }
    totals = steps["totals"]
    drafted = total("claims_drafted")
    errors = sum(1 for r in records if r.get("error"))
    return {
        "questions": n,
        "errors": errors,
        "exact_match": round(total("em") / n, 4),
        "f1": round(total("f1") / n, 4),
        "citation_precision": round(total("cite_correct") / max(total("cite_total"), 1), 4),
        "citation_recall": round(total("gold_found") / max(total("gold_total"), 1), 4),
        "supported_claim_rate": round(total("claims_kept") / drafted, 4) if drafted else None,
        "seconds_per_question": round(total("seconds") / n, 2),
        "llm_calls_per_question": round(totals.get("llm_calls", 0) / n, 2),
        "tokens_per_question": round(
            (totals.get("prompt_tokens", 0) + totals.get("completion_tokens", 0)) / n, 1
        ),
        "cost_usd_per_question": round(totals.get("cost_usd", 0) / n, 6),
        "reference_cost_usd_per_question": round(totals.get("reference_cost_usd", 0) / n, 6),
        "per_agent_per_question": per_agent,
    }


def evaluate(
    questions: list[Question],
    llm: ChatLLM,
    tools: Toolbox,
    *,
    systems: Iterable[str] = SYSTEMS,
    config: ResearchConfig | None = None,
    trace: Trace | None = None,
    details: dict[str, dict[str, Any]] | None = None,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    retriever: Retriever | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run every system on every question; reuse records already in ``details``."""
    cfg = config or ResearchConfig(auto_approve=True)
    if not cfg.auto_approve:
        raise ValueError("evaluation needs auto_approve=True (no human in the loop)")
    log = trace or Trace(Path("runs/research_eval_trace.json"))
    done = details if details is not None else {}
    out: dict[str, list[dict[str, Any]]] = {}
    for system in systems:
        if system not in SYSTEMS:
            raise ValueError(f"unknown system {system!r}; choose from {SYSTEMS}")
        out[system] = []
        for question in questions:
            key = f"{system}:{question['id']}"
            if key not in done:
                try:
                    done[key] = run_question(
                        system,
                        question,
                        llm=llm,
                        tools=tools,
                        trace=log,
                        config=cfg,
                        retriever=retriever,
                    )
                except Exception as exc:  # noqa: BLE001 - one failed question must not stop the eval
                    done[key] = {
                        "id": question["id"],
                        "system": system,
                        "error": f"{type(exc).__name__}: {exc}",
                        "steps": [],
                        "seconds": 0.0,
                        "answer": "",
                        **score(question, {}),
                    }
                if on_record:
                    on_record(done[key])
            out[system].append(done[key])
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(prog="python -m research.evaluate", description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_PATH))
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, default=None, help="first N questions only")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--model", default=None, help="Ollama model (default: qwen3:8b)")
    parser.add_argument("--out", default=str(DEFAULT_SUMMARY))
    parser.add_argument("--details", default=str(DEFAULT_DETAILS))
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--retrieval", default="hybrid", choices=["hybrid", "lexical"])
    parser.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples")
    args = parser.parse_args(argv)

    questions = load(args.data, args.split)[: args.limit]
    llm = OllamaChat(args.model) if args.model else OllamaChat()
    if not llm.is_available():
        print(f"Ollama model {llm.model!r} not reachable at {llm.base_url}", file=sys.stderr)
        return 2
    details_path = Path(args.details)
    details: dict[str, dict[str, Any]] = {}
    if details_path.exists():
        details = json.loads(details_path.read_text(encoding="utf-8"))

    def checkpoint(record: dict[str, Any]) -> None:
        details_path.parent.mkdir(parents=True, exist_ok=True)
        details_path.write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
        status = record.get("error") or f"EM={record['em']:.0f} F1={record['f1']:.2f}"
        print(
            f"[{record['system']}] {record['id']}: {status} ({record['seconds']:.0f}s)", flush=True
        )

    config = ResearchConfig(auto_approve=True, reference=args.reference)
    tools = Toolbox(PoliteFetcher())
    retriever = make_retriever(args.retrieval)
    results = evaluate(
        questions,
        llm,
        tools,
        systems=[s.strip() for s in args.systems.split(",") if s.strip()],
        config=config,
        details=details,
        on_record=checkpoint,
        retriever=retriever,
    )
    kw = {"samples": args.bootstrap}
    summary: dict[str, Any] = {
        "dataset": "HotpotQA distractor validation, fixed seeded subset (research/dataset.py)",
        "split": args.split,
        "model": llm.model,
        "reference_prices": args.reference,
        "machine": f"{platform.system()} {platform.machine()}",
        "retrieval": getattr(retriever, "name", "lexical"),
        "systems": {system: aggregate(records) for system, records in results.items()},
        "confidence_95": {system: intervals(records, **kw) for system, records in results.items()},
    }
    if {"multi_agent", "baseline"} <= results.keys():
        summary["difference_multi_minus_baseline_95"] = differences(
            results["multi_agent"], results["baseline"], **kw
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "dataset"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
