"""``python -m bench``: run the benchmark, write ``bench/results.json`` and a chart.

Scenarios (5 fixed goals each):

* deterministic fake LLM (fixed latency per call), parallel and sequential;
* the same with ``--fail-demo`` (one scripted failing worker);
* local Ollama model (default ``qwen3:8b``, thinking off, seed 0), parallel,
  only if the server answers; otherwise the row is skipped and the reason recorded.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
from pathlib import Path
from typing import Any

from bench.core import GOALS, Metrics, evaluate
from bench.plot import plot_results
from pipeline.llm import DEFAULT_MODEL, DEFAULT_OLLAMA_URL, DEFAULT_SEED, FakeLLM, OllamaLLM

ROOT = Path(__file__).resolve().parents[1]
BEFORE_PATH = ROOT / "bench" / "results_before.json"


def build_parser() -> argparse.ArgumentParser:
    """Define the benchmark CLI."""
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__.splitlines()[0])
    parser.add_argument("--latency", type=float, default=0.1, help="fake LLM seconds per call")
    parser.add_argument("--repeats", type=int, default=3, help="repeats of the fake scenarios")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--no-ollama", action="store_true", help="skip the Ollama scenario")
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "results.json")
    parser.add_argument("--plot", type=Path, default=ROOT / "docs" / "bench.png")
    return parser


def run_fake(latency: float, repeats: int) -> dict[str, dict[str, Any]]:
    """Fake-LLM scenarios: parallel vs sequential, normal and fail-demo."""
    rows: dict[str, dict[str, Any]] = {}
    for name, fail_demo in (("fake", False), ("fake_fail_demo", True)):
        par = evaluate(lambda: FakeLLM(latency), fail_demo=fail_demo, repeats=repeats)
        seq = evaluate(
            lambda: FakeLLM(latency), fail_demo=fail_demo, max_concurrency=1, repeats=repeats
        )
        rows[name] = {
            **par.as_dict(),
            "sequential_seconds_per_goal": round(seq.seconds_per_goal, 3),
            "speedup": round(seq.seconds_per_goal / par.seconds_per_goal, 2),
        }
        print(f"{name}: {rows[name]}", flush=True)
    return rows


def run_ollama(model: str, url: str) -> dict[str, Any]:
    """Ollama scenario (parallel only); returns ``{"skipped": reason}`` if unavailable."""
    llm = OllamaLLM(model, url)
    if not llm.is_available():
        reason = f"Ollama model '{model}' not reachable at {url}"
        print(f"ollama: skipped ({reason})", flush=True)
        return {"model": model, "skipped": reason}

    def log(goal: str, seconds: float, accepted: int, jobs: int) -> None:
        print(f"  ollama {goal!r}: {accepted}/{jobs} accepted in {seconds:.1f}s", flush=True)

    metrics: Metrics = evaluate(lambda: OllamaLLM(model, url), on_run=log)
    row = {"model": model, "think": False, "seed": DEFAULT_SEED, **metrics.as_dict()}
    print(f"ollama: {row}", flush=True)
    return row


def main(argv: list[str] | None = None) -> int:
    """Run all scenarios, write the JSON results and the PNG chart."""
    args = build_parser().parse_args(argv)
    random.seed(DEFAULT_SEED)  # nothing here is random today; pinned for future scenarios
    results: dict[str, Any] = {
        "config": {
            "goals": list(GOALS),
            "fake_latency_s": args.latency,
            "fake_repeats": args.repeats,
            "seed": DEFAULT_SEED,
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        "after": run_fake(args.latency, args.repeats),
    }
    if args.no_ollama:
        results["after"]["ollama"] = {"model": args.model, "skipped": "--no-ollama"}
    else:
        results["after"]["ollama"] = run_ollama(args.model, args.ollama_url)
    if BEFORE_PATH.exists():
        results["before"] = json.loads(BEFORE_PATH.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_results(results, args.plot)
    print(f"wrote {args.out} and {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
