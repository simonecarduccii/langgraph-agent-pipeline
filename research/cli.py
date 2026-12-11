"""Command line for research sessions.

Start (pauses for approval before the final draft)::

    python -m research start "Who founded the Teatro alla Scala?" --thread scala

Resume later, even from a new process (state is in the SQLite checkpoint)::

    python -m research resume scala --approve
    python -m research resume scala --feedback "also find who designed the building"

Show where a thread stands::

    python -m research status scala

Bohème article draft in Italian (numbered sources and a verification sheet)::

    python -m research article --topic "Maurizio Cattelan"
    python -m research article --from-queue review_queue.json --pick 2
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from pipeline.trace import DEFAULT_TRACE_PATH
from research.article import candidate_urls, load_candidate, question_for, render_markdown, slug
from research.graph import ResearchConfig
from research.http import PoliteFetcher
from research.llm import DEFAULT_REFERENCE, REFERENCE_PRICES, ChatLLM, OllamaChat
from research.retrieval import make_retriever
from research.runner import KINDS, Outcome, ResearchSession
from research.tools import Toolbox

DEFAULT_DB = Path("runs/research.sqlite")


def build_parser() -> argparse.ArgumentParser:
    """Define the CLI."""
    parser = argparse.ArgumentParser(prog="python -m research", description=__doc__.split("\n")[0])
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite checkpoint file")
    parser.add_argument("--trace-path", default=str(DEFAULT_TRACE_PATH))
    parser.add_argument("--model", default=None, help="Ollama model (default: qwen3:8b)")
    parser.add_argument("--reference", default=DEFAULT_REFERENCE, choices=sorted(REFERENCE_PRICES))
    parser.add_argument("--report", default=None, help="write the outcome as JSON here")
    parser.add_argument(
        "--retrieval",
        default="hybrid",
        choices=["hybrid", "lexical"],
        help="passage ranking: lexical + nomic-embed-text, or lexical only",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start", help="start a new research thread")
    start.add_argument("question")
    start.add_argument("--thread", default=None, help="thread id (default: random)")
    start.add_argument("--kind", default="article", choices=KINDS)
    start.add_argument("--language", default="Italian")
    start.add_argument("--wiki-lang", default="it", help="Wikipedia edition, e.g. it, en")
    start.add_argument(
        "--sources",
        default="wikipedia",
        help="comma-separated backends: wikipedia, wikidata, arxiv",
    )
    start.add_argument(
        "--url", action="append", default=[], help="page to read (robots.txt obeyed)"
    )
    start.add_argument("--auto-approve", action="store_true", help="do not pause for approval")

    resume = sub.add_parser("resume", help="answer the approval of a paused thread")
    resume.add_argument("thread")
    group = resume.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", action="store_true")
    group.add_argument("--feedback", help="reject and ask the researcher for more")
    group.add_argument("--reject", action="store_true", help="reject and stop")
    resume.add_argument("--wiki-lang", default="it")
    resume.add_argument("--sources", default="wikipedia")

    article = sub.add_parser(
        "article", help="Bohème: Italian draft with numbered sources and a verification sheet"
    )
    what = article.add_mutually_exclusive_group(required=True)
    what.add_argument("--topic", help="artist or theme")
    what.add_argument("--from-queue", help="boheme-scout review_queue.json")
    article.add_argument("--pick", default="1", help="queue item: position (1-based) or name")
    article.add_argument("--out", default=None, help="Markdown file (default: runs/articoli/)")
    article.add_argument("--thread", default=None)
    article.add_argument("--wiki-lang", default="it,en", help="Wikipedia editions, in order")
    article.add_argument("--sources", default="wikipedia,wikidata")
    article.add_argument(
        "--url", action="append", default=[], help="extra page (robots.txt obeyed)"
    )
    article.add_argument(
        "--review", action="store_true", help="pause for approval of the notes before writing"
    )
    resume.add_argument("--out", default=None, help="write the article draft here (Markdown)")

    status = sub.add_parser("status", help="show a thread")
    status.add_argument("thread")
    return parser


def _print(outcome: Outcome, args: argparse.Namespace) -> None:
    if outcome.paused and outcome.pending:
        pending = outcome.pending
        print(f"PAUSED for approval (thread {outcome.thread_id})")
        print("Notes:")
        for note in pending.get("notes", []):
            print(f"  - {note['fact']} [{', '.join(note['sources'])}]")
        print("Sources:")
        for source in pending.get("sources", []):
            print(f"  {source['id']} {source['title']} <{source['url']}>")
        print(
            f"\nApprove with: python -m research resume {outcome.thread_id} --approve\n"
            f"or ask for more: python -m research resume {outcome.thread_id} --feedback '...'"
        )
    elif outcome.final:
        final = outcome.final
        print(f"[{final.get('status')}] {final.get('answer', '')}\n")
        print(final.get("text", ""))
        refs = final.get("references", [])
        if refs:
            print("\nSources:")
            for ref in refs:
                print(f"  [{ref['id']}] {ref['title']} <{ref['url']}>")
        for claim in final.get("dropped", []):
            print(f"  (removed, not supported by its source: {claim['text']})")
    totals = outcome.metrics["totals"]
    if totals:
        print(
            f"\n{totals.get('llm_calls', 0):.0f} LLM calls, "
            f"{totals.get('prompt_tokens', 0) + totals.get('completion_tokens', 0):.0f} tokens, "
            f"${totals.get('cost_usd', 0):.2f} local, "
            f"${totals.get('reference_cost_usd', 0):.4f} at {args.reference} prices; "
            f"this call {outcome.seconds:.1f}s; trace: {args.trace_path}",
            file=sys.stderr,
        )
    if args.report:
        report: dict[str, Any] = {
            "thread_id": outcome.thread_id,
            "paused": outcome.paused,
            "pending": outcome.pending,
            "final": outcome.final,
            "metrics": outcome.metrics,
            "steps": outcome.steps,
        }
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None, llm: ChatLLM | None = None) -> int:
    """Run the CLI; ``llm`` can be injected (tests), otherwise Ollama is used."""
    args = build_parser().parse_args(argv)
    if llm is None:
        ollama = OllamaChat(args.model) if args.model else OllamaChat()
        if args.command != "status" and not ollama.is_available():
            print(
                f"Ollama model {ollama.model!r} not reachable at {ollama.base_url}", file=sys.stderr
            )
            return 2
        llm = ollama
    backends = tuple(
        b.strip() for b in getattr(args, "sources", "wikipedia").split(",") if b.strip()
    )
    try:
        tools = Toolbox(PoliteFetcher(), backends, getattr(args, "wiki_lang", "it"))
        candidate: dict[str, Any] | None = None
        if args.command == "article":
            if args.from_queue:
                candidate = load_candidate(args.from_queue, args.pick)
                args.topic = str(candidate["name"])
                args.url = [*args.url, *candidate_urls(candidate)]
            args.thread = args.thread or f"art-{slug(args.topic)[:30]}-{uuid.uuid4().hex[:4]}"
            args.out = args.out or str(Path("runs/articoli") / f"{slug(args.topic)}.md")
        auto = getattr(args, "auto_approve", False) or (
            args.command == "article" and not args.review
        )
        config = ResearchConfig(auto_approve=auto, reference=args.reference)
        retriever = make_retriever(args.retrieval) if args.command != "status" else None
        with ResearchSession(
            llm,
            tools,
            db_path=args.db,
            trace_path=args.trace_path,
            config=config,
            retriever=retriever,
        ) as session:
            if args.command == "start":
                outcome = session.start(
                    args.question,
                    thread_id=args.thread or uuid.uuid4().hex[:8],
                    kind=args.kind,
                    language=args.language,
                    seed_urls=args.url,
                )
            elif args.command == "article":
                outcome = session.start(
                    question_for(args.topic),
                    thread_id=args.thread,
                    kind="article",
                    language="Italian",
                    seed_urls=args.url,
                )
            elif args.command == "resume":
                outcome = session.resume(
                    args.thread,
                    approved=args.approve,
                    feedback="" if args.reject else (args.feedback or ""),
                )
            else:
                outcome = session.status(args.thread)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print(outcome, args)
    out = getattr(args, "out", None)
    if out and outcome.final and outcome.final.get("checks") is not None:
        topic = getattr(args, "topic", None) or outcome.thread_id
        markdown = render_markdown(topic, outcome.final, model=llm.model, candidate=candidate)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(markdown, encoding="utf-8")
        print(f"\nBozza con fonti e scheda delle verifiche: {out}")
    return 0
