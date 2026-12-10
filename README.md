# langgraph-agent-pipeline

A small, fully local multi-agent pipeline built on [LangGraph](https://github.com/langchain-ai/langgraph).
A **planner** splits a goal into jobs, **workers** run them **in parallel**, a **judge**
scores every output (0–10 plus a reason) and either accepts it or sends it back for a
**bounded retry**. When the retries run out, the pipeline **degrades gracefully**: it keeps
the partial result instead of failing the whole run. An **aggregator** merges everything (fan-in).

Every step is written to a JSON **trace**, which a separate dashboard reads.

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
| `worker` | Runs one job. Exceptions are caught and turned into an error payload; the result goes to the judge via `Command(goto=Send("judge", …))`. |
| `judge` | Asks the LLM for `{"score", "reason"}` (JSON mode in Ollama; heuristic fallback if the answer is malformed). Score ≥ 7 means accepted; otherwise it re-sends the job to `worker` with `attempt + 1` until `max_retries`, then keeps the partial output. |
| `aggregate` | Declared with `defer=True`, so it runs **once**, after every branch, including late retries, has finished. It merges the results in job order and marks partial ones. |

**State design.** Branch-local data (job, attempt, output) travels inside `Send`
payloads, never in the shared state. The only key written by parallel branches is
`results: Annotated[list[JobResult], operator.add]`, whose reducer concatenates the
updates. This is what avoids LangGraph's `INVALID_CONCURRENT_GRAPH_UPDATE`.

```
pipeline/
  state.py    typed state + reducer
  planner.py  goal -> jobs
  judge.py    LLM judge, JSON parsing, heuristic fallback
  graph.py    LangGraph wiring (fan-out, retry loop, deferred fan-in)
  runner.py   Pipeline facade (run + save trace)
  llm.py      OllamaLLM (stdlib HTTP) and deterministic FakeLLM
  trace.py    dashboard trace, thread-safe, atomic write
  cli.py      python -m pipeline
eval/run_eval.py
tests/test_pipeline.py
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[test]'

# local model via Ollama (http://localhost:11434, override with OLLAMA_HOST)
ollama pull llama3.2
python -m pipeline "Prepare a product launch plan" --model llama3.2

# failure demo: worker-1 crashes, then returns truncated output, exhausts its
# retries and ends up as a PARTIAL result while the other jobs succeed
python -m pipeline "Prepare a product launch plan" --fail-demo

# no Ollama at all: deterministic offline model
python -m pipeline "Prepare a product launch plan" --fake-llm --fail-demo --trace-path runs/trace.json
```

Options: `--trace-path` (default `~/.config/dashboard/pipeline_trace.json`), `--model`,
`--ollama-url`, `--max-retries` (default 2), `--jobs` (default 3), `--fake-llm`.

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
pytest -q     # 10 passed, about 2.5 s, no network
```

All tests use the deterministic `FakeLLM`. They cover:

- **real parallelism**: the fake model records peak concurrent calls (asserted == 3), and the
  run takes 3 super-steps of latency, not 7;
- a sequential baseline (`max_concurrency=1`) for comparison;
- **judge rejects, then retry succeeds**: a flaky model times out once and the job is accepted on attempt 2;
- **failure beyond the retry limit**: `--fail-demo` gives 2 retries, then a `fallimento` and a PARTIAL line, while the other jobs still complete;
- **trace contract**: exact keys, allowed types, ISO timestamps, `voto` only where expected, atomic replace with no leftover temp files;
- judge/planner parsers and the CLI.

## Metrics

`python eval/run_eval.py [--ollama --model <name>]` runs 5 goals. Each goal runs twice:
once with parallel branches and once with `max_concurrency=1`, which is the sequential baseline.
Acceptance = jobs accepted by the judge / total jobs.

Measured on an Apple Silicon Mac (fake LLM: 0.1 s simulated latency per call):

| Scenario | Acceptance | Mean retries / goal | Parallel s / goal | Sequential s / goal | Speed-up |
|---|---:|---:|---:|---:|---:|
| fake LLM | 100% | 0.00 | 0.34 | 0.76 | 2.3x |
| fake LLM, `--fail-demo` | 67% | 2.00 | 0.55 | 0.77 | 1.4x |
| Ollama `qwen2.5-coder:7b` (local, default server settings) | 100% | 0.00 | 32.50 | 29.07 | 0.9x |

The speed-up for the fake model is close to the theoretical 7 calls / 3 super-steps ≈ 2.3x.
With `--fail-demo`, the retried branch adds serial super-steps at the end, so the gain shrinks.

With a real local model there was **no speed-up (0.9x)**. The graph does send the three
requests at once, but this Ollama server handled them one after another, so concurrency
only adds overhead. The 100% acceptance also shows how lenient a small model is when it
judges its own output (see Limits).

## Limits

- **The judge is the same small model as the workers.** Scores are noisy and lenient. A
  stronger or separate judge model, or a rubric with reference answers, would be needed for real quality control.
- **Ollama parallelism depends on the server.** Ollama serves requests concurrently only up to
  `OLLAMA_NUM_PARALLEL` and the available memory. On a laptop, one 7B model gives a much smaller speed-up
  than the fake model shows.
- **The fake model measures orchestration, not quality.** Its 100% acceptance only means the
  graph behaves as designed.
- **The failure demo is scripted.** `--fail-demo` targets job 1 on purpose. Real failures come
  from timeouts or low scores and go through the same retry path, which the flaky-model test covers.
- No persistence or checkpointing: a crashed process loses the run (LangGraph checkpointers would fix this);
  retries are immediate (no backoff); the planner always produces a flat list of jobs, with no dependencies between them.
- The trace is written once at the end of a run, not streamed live.
