# langgraph-agent-pipeline

[![CI](https://github.com/simonecarduccii/langgraph-agent-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/simonecarduccii/langgraph-agent-pipeline/actions/workflows/ci.yml)

A small, fully local multi-agent pipeline built on [LangGraph](https://github.com/langchain-ai/langgraph).
A **planner** splits a goal into jobs, **workers** run them **in parallel**, a **judge**
scores every output (0–10 plus a reason) and either accepts it or sends it back for a
**bounded retry**. When the retries run out, the pipeline **degrades gracefully**: it keeps
the partial result instead of failing the whole run. An **aggregator** merges everything (fan-in).

Every step is written to a JSON **trace**, which a separate dashboard reads.


## Run it in one command

```bash
pip install -e '.[dev]' && make bench     # or: python -m bench
```

This runs the 5 fixed goals with the deterministic fake LLM (and with `qwen3:8b` via
Ollama if a server answers on `OLLAMA_HOST`, else that row is skipped and the reason
is recorded), then writes `bench/results.json` and `docs/bench.png`.
`make check` runs ruff, mypy and pytest with coverage (the same steps as CI).

## Problem

LLM agents fail in ordinary ways: timeouts, empty answers, low-quality drafts. A naive
sequential chain is slow, and one bad step either crashes it or silently gets through.
This project shows a pattern for handling that:

- independent work runs concurrently, so wall time is close to the slowest branch, not the sum;
- quality is checked explicitly by a judge, not assumed;
- failures are isolated per branch, retried a fixed number of times, then reported as partial;
- everything is observable through a structured event trace.

## Architecture

```mermaid
flowchart LR
    S([START]) --> P[planner]
    P -- "Send × N (fan-out)" --> W[worker]
    W -- "Send(output | error)" --> J{judge}
    J -- "score < 7 and attempts left: Send(attempt+1)" --> W
    J -- "accepted, or retries exhausted (partial)" --> A[aggregate<br/>deferred fan-in]
    A --> E([END])
```

| Node | Role |
|---|---|
| `planner` | Asks the LLM for N independent sub-tasks (falls back to fixed templates if the answer cannot be parsed). Its conditional edge returns one `Send("worker", …)` per job, so LangGraph runs all workers in the same super-step, in parallel. |
| `worker` | Runs one job. Exceptions are caught and turned into an error payload; the result goes to the judge via `Command(goto=Send("judge", …))`. On a retry the prompt includes the judge's reason for rejecting the previous attempt. |
| `judge` | First a cheap **pre-check**: empty, too short or truncated output is rejected without an LLM call (no model can rescue it). Otherwise it asks the LLM for `{"score", "reason"}` (JSON mode in Ollama; heuristic fallback if the answer is malformed or the call fails). Score ≥ 7 means accepted; otherwise it re-sends the job to `worker` with `attempt + 1` and the reason as feedback, until `max_retries`, then keeps the partial output. |
| `aggregate` | Declared with `defer=True`, so it runs **once**, after every branch, including late retries, has finished. It merges the results in job order and marks partial ones. |

**State design.** Branch-local data (job, attempt, output) travels inside `Send`
payloads, never in the shared state. The only key written by parallel branches is
`results: Annotated[list[JobResult], operator.add]`, whose reducer concatenates the
updates. This is what avoids LangGraph's `INVALID_CONCURRENT_GRAPH_UPDATE`.

```
pipeline/
  state.py    typed state + reducer
  planner.py  goal -> jobs
  judge.py    pre-check, LLM judge, JSON parsing, heuristic fallback
  graph.py    LangGraph wiring (fan-out, retry loop, deferred fan-in)
  runner.py   Pipeline facade (run + save trace)
  llm.py      OllamaLLM (stdlib HTTP, think off, seed, token caps, LLMError) and FakeLLM
  trace.py    dashboard trace, thread-safe, atomic write
  cli.py      python -m pipeline
bench/
  core.py     fixed goals + evaluate() -> Metrics
  __main__.py python -m bench: results.json + docs/bench.png
  plot.py     before/after chart
tests/        pytest suite (fake LLM, fake Ollama HTTP server)
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

# local model via Ollama (http://localhost:11434, override with OLLAMA_HOST / OLLAMA_MODEL)
ollama pull qwen3:8b
python -m pipeline "Prepare a product launch plan"            # default model: qwen3:8b

# failure demo: worker-1 crashes, then returns truncated output, exhausts its
# retries and ends up as a PARTIAL result while the other jobs succeed
python -m pipeline "Prepare a product launch plan" --fail-demo

# no Ollama at all: deterministic offline model
python -m pipeline "Prepare a product launch plan" --fake-llm --fail-demo --trace-path runs/trace.json
```

Options: `--trace-path` (default `~/.config/dashboard/pipeline_trace.json`), `--model`,
`--ollama-url`, `--max-retries` (default 2, must be ≥ 0), `--jobs` (default 3, ≥ 1), `--fake-llm`.
Requests to Ollama use `temperature=0`, `seed=0`, `think=false` (qwen3 answers directly
instead of reasoning first) and a per-role `num_predict` cap. Backend failures raise
`pipeline.llm.LLMError` with the cause (unreachable server, HTTP status, malformed JSON);
the graph catches them per branch, so one failing call never crashes the run.

Sample output with `--fake-llm --fail-demo`:

```
[0] Completed: Research key facts for: Plan a team offsite
[1] PARTIAL (score 2/10) FAIL_DEMO: draft truncated before
[2] Completed: Identify risks and next steps for: Plan a team offsite

2/3 jobs accepted in 0.31s; trace: runs/trace.json
```

### Trace format (dashboard contract)

A JSON list, written atomically (temporary file in the same directory, `fsync`, `os.replace`):

```json
{"t": "2026-12-10T17:07:40.852769+00:00", "type": "voto_giudice",
 "agente": "judge", "dettaglio": "worker-1: Output is truncated or incomplete", "voto": 2}
```

`type` is one of `piano`, `lavoro_avviato`, `output`, `voto_giudice`, `fallimento`, `retry`.
`voto` is present only on `voto_giudice`. Field names are Italian because that is the
dashboard's existing schema.

## Tests

```bash
make check    # ruff check + ruff format --check + mypy (strict) + pytest with coverage
pytest        # 45 passed, ~8 s, coverage 98% (fails below 85%), no network
pytest -m ollama   # opt-in smoke test against a real local Ollama
```

Tests use the deterministic `FakeLLM` or a tiny in-process HTTP server that imitates
Ollama's API; nothing needs a network or a model, so CI (`.github/workflows/ci.yml`,
Python 3.10 and 3.12) runs them all. They cover:

- **real parallelism**: the fake model records peak concurrent calls (asserted == 3), and the
  run takes 3 super-steps of latency, not 7;
- a sequential baseline (`max_concurrency=1`) for comparison;
- **judge rejects, then retry succeeds**: a flaky model times out once and the job is accepted on attempt 2;
- **failure beyond the retry limit**: `--fail-demo` gives 2 retries, then a `fallimento` and a PARTIAL line, while the other jobs still complete;
- **trace contract**: exact keys, allowed types, ISO timestamps, `voto` only where expected, atomic replace with no leftover temp files;
- judge pre-check (no LLM call on hopeless output), heuristic fallback, malformed scores (NaN, inf);
- Ollama client: request body (think off, seed, caps, JSON mode), `<think>` stripping, every error path;
- planner fallbacks, argument validation, the CLI and `python -m pipeline`, the benchmark harness.

## Metrics

`make bench` (= `python -m bench`) runs the 5 fixed goals of `bench/core.py`. Metrics:
**seconds per goal** (one goal = one task, mean wall time of a full run) and **judge
acceptance** (jobs accepted / jobs). Fake-LLM scenarios use 0.1 s simulated latency per
call and are repeated 3 times; each also runs with `max_concurrency=1` as the sequential
baseline. Ollama requests use `temperature=0`, `seed=0`. Raw numbers: `bench/results.json`
(after) and `bench/results_before.json` (before, measured on the original code first).

![Before/after benchmark](docs/bench.png)

| Scenario | Metric | Before | After |
|---|---|---:|---:|
| fake LLM | parallel s / goal | 0.33 | 0.33 |
| fake LLM | sequential s / goal | 0.76 | 0.76 |
| fake LLM | judge acceptance | 100% | 100% |
| fake LLM, `--fail-demo` | parallel s / goal | 0.55 | **0.33** (−40%) |
| fake LLM, `--fail-demo` | sequential s / goal | 0.75 | **0.55** (−27%) |
| fake LLM, `--fail-demo` | judge acceptance | 67% | 67% (by design) |
| Ollama `qwen3:8b`, parallel | s / goal | 203.2 | **45.1** (4.5x faster) |
| Ollama `qwen3:8b`, parallel | judge acceptance | 100% | 100% |
| Ollama `qwen3:8b`, parallel | retries / goal | 0.4 | 0.0 |

Apple Silicon Mac, local Ollama 0.40, shared with other local jobs during the run, so
the Ollama times are indicative (± tens of seconds), not a controlled measurement.

What changed, and why each number moved:

- **Ollama 203 s → 45 s per goal.** qwen3 is a reasoning model: by default it writes a long
  hidden `<think>` block before every answer, which the old client generated and then
  threw away. Requests now send `think: false`, cap output per role (`num_predict`: planner
  160, worker 256, judge 96 tokens) and keep the model loaded (`keep_alive`). Acceptance
  stayed at 100%; the old run needed 2 retries (two first attempts scored below 7), this one none.
- **Fail-demo 0.55 s → 0.33 s.** The judge now runs a deterministic pre-check before the LLM:
  empty, too short or truncated output is rejected immediately. In the demo the two
  truncated retries no longer cost an LLM call each, so the failing branch finishes as fast
  as the healthy ones. Scores and outcomes are identical (same 2/10, same PARTIAL line).
- **Fake parallel 0.33 s is already at the floor**: 3 super-steps (planner, workers, judges)
  × 0.1 s. Parallel vs sequential: 2.3x, i.e. 7 calls in 3 steps.
- **Acceptance did not change, on purpose.** 100% is the ceiling for the normal runs; the
  fail-demo's 67% is the scripted failing job, and making it "pass" would hide the
  degradation path the demo exists to show. Retries now carry the judge's reason as
  feedback to the worker, which is what should lift acceptance on harder tasks; these 5
  goals do not trigger it.

## Limits

- **The judge is the same small model as the workers.** Scores are noisy and lenient. A
  stronger or separate judge model, or a rubric with reference answers, would be needed for real quality control.
- **Ollama parallelism depends on the server.** Ollama serves requests concurrently only up to
  `OLLAMA_NUM_PARALLEL` and the available memory. On a laptop, one 8B model gives a much smaller speed-up
  than the fake model shows (an earlier `qwen2.5-coder:7b` run measured 0.9x: no gain at all).
- **The fake model measures orchestration, not quality.** Its 100% acceptance only means the
  graph behaves as designed.
- **The failure demo is scripted.** `--fail-demo` targets job 1 on purpose. Real failures come
  from timeouts or low scores and go through the same retry path, which the flaky-model test covers.
- No persistence or checkpointing: a crashed process loses the run (LangGraph checkpointers would fix this);
  retries are immediate (no backoff); the planner always produces a flat list of jobs, with no dependencies between them.
- The trace is written once at the end of a run, not streamed live.
