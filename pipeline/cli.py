"""Command line: ``python -m pipeline "goal" [--fail-demo] [--trace-path PATH]``."""

from __future__ import annotations

import argparse
import sys

from pipeline.llm import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, LLM, FakeLLM, OllamaLLM
from pipeline.runner import Pipeline
from pipeline.trace import DEFAULT_TRACE_PATH


def _non_negative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {number}")
    return number


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Define the CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="python -m pipeline", description="Parallel LangGraph agent pipeline"
    )
    parser.add_argument("goal", help="objective for the planner")
    parser.add_argument(
        "--fail-demo",
        action="store_true",
        help="make one worker fail to show retries and degradation",
    )
    parser.add_argument(
        "--trace-path",
        default=str(DEFAULT_TRACE_PATH),
        help="trace JSON output (default: %(default)s)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="use the deterministic offline model instead of Ollama",
    )
    parser.add_argument("--max-retries", type=_non_negative, default=2)
    parser.add_argument("--jobs", type=_positive, default=3, help="number of parallel jobs")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline and print the merged result; return the exit code."""
    args = build_parser().parse_args(argv)
    if not args.goal.strip():
        print("The goal must not be empty.", file=sys.stderr)
        return 2
    llm: LLM
    if args.fake_llm:
        llm = FakeLLM()
    else:
        ollama = OllamaLLM(args.model, args.ollama_url)
        if not ollama.is_available():
            print(
                f"Ollama model '{args.model}' not reachable at {args.ollama_url}. "
                "Start Ollama, pull the model, or pass --fake-llm.",
                file=sys.stderr,
            )
            return 2
        llm = ollama
    pipeline = Pipeline(
        llm,
        fail_demo=args.fail_demo,
        trace_path=args.trace_path,
        max_retries=args.max_retries,
        num_jobs=args.jobs,
    )
    run = pipeline.run(args.goal)
    print(run.final)
    print(
        f"\n{run.accepted}/{len(run.results)} jobs accepted in {run.seconds:.2f}s; "
        f"trace: {pipeline.trace.path}",
        file=sys.stderr,
    )
    return 0
