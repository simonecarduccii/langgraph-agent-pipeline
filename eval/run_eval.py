"""Evaluate the pipeline on five goals.

Measures, per scenario: judge acceptance rate (jobs accepted / jobs), mean
retries per goal, and wall time with parallel branches vs. the same graph run
with ``max_concurrency=1`` (sequential baseline).

    python eval/run_eval.py                      # deterministic fake LLM, offline
    python eval/run_eval.py --ollama --model qwen2.5-coder:7b
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import Pipeline  # noqa: E402
from pipeline.llm import LLM, FakeLLM, OllamaLLM  # noqa: E402

GOALS = ["Plan a community vegetable garden", "Explain how home solar panels work",
         "Improve onboarding for new engineers", "Design a four-week study schedule",
         "Reduce household food waste"]


def evaluate(make_llm: Callable[[], LLM], fail_demo: bool, workdir: Path) -> dict:
    """Run every goal in parallel and sequential mode; return aggregate metrics."""
    jobs = accepted = retries = 0
    parallel, sequential = [], []
    for i, goal in enumerate(GOALS):
        for concurrency, times in ((None, parallel), (1, sequential)):
            p = Pipeline(make_llm(), fail_demo=fail_demo, max_concurrency=concurrency,
                         trace_path=workdir / f"trace-{i}-{concurrency}.json")
            run = p.run(goal)
            times.append(run.seconds)
            if concurrency is None:
                jobs += len(run.results)
                accepted += sum(r["accepted"] for r in run.results)
                retries += p.trace.count("retry")
    return {"acceptance": accepted / jobs, "retries": retries / len(GOALS),
            "parallel": statistics.mean(parallel), "sequential": statistics.mean(sequential)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ollama", action="store_true", help="also evaluate local Ollama")
    parser.add_argument("--model", default="llama3.2")
    parser.add_argument("--latency", type=float, default=0.1,
                        help="simulated fake-LLM latency per call, seconds")
    args = parser.parse_args()

    scenarios: list[tuple[str, Callable[[], LLM], bool]] = [
        ("fake LLM", lambda: FakeLLM(args.latency), False),
        ("fake LLM, --fail-demo", lambda: FakeLLM(args.latency), True),
    ]
    if args.ollama:
        if not OllamaLLM(args.model).is_available():
            sys.exit(f"Ollama model {args.model} not available")
        scenarios.append((f"Ollama {args.model}", lambda: OllamaLLM(args.model), False))

    print("| Scenario | Acceptance | Mean retries / goal | Parallel s / goal "
          "| Sequential s / goal | Speed-up |")
    print("|---|---:|---:|---:|---:|---:|")
    with tempfile.TemporaryDirectory() as tmp:
        for name, make_llm, fail_demo in scenarios:
            m = evaluate(make_llm, fail_demo, Path(tmp))
            print(f"| {name} | {m['acceptance']:.0%} | {m['retries']:.2f} | "
                  f"{m['parallel']:.2f} | {m['sequential']:.2f} | "
                  f"{m['sequential'] / m['parallel']:.1f}x |", flush=True)


if __name__ == "__main__":
    main()
