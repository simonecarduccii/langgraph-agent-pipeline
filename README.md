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

## Research agents: articles with verified sources

The second graph (`research/`) turns the pipeline into a research-and-writing team for
Bohème articles: every sentence of the draft cites a public source, and a verifier
checks each one against the text of that source before it can stay.

```mermaid
flowchart LR
    S([START]) --> R[researcher<br/>Wikipedia · Wikidata · arXiv · web pages]
    R --> A[analyst<br/>facts + citations]
    A -- "facts missing, hops left" --> R
    A --> H{{approval<br/>interrupt: human}}
    H -- "feedback: research more" --> R
    H -- approved --> W[writer<br/>cited sentences]
    W -- "Send × claims (parallel)" --> V[verify]
    V --> D[verdict<br/>deferred fan-in]
    D -- "unsupported claims, rounds left" --> W
    D --> F[finalize<br/>drop what is still unsupported]
    F --> E([END])
```

| Agent | Role |
|---|---|
| `researcher` | Asks the model for entity-style search queries, then calls real tools: Wikipedia search + plain-text article (any language edition, `--wiki-lang it`), Wikidata entity search, arXiv search, and `--url` pages. Sources get ids `S1…S12`. |
| `analyst` | Ranks passages of all sources (BM25-style fused with `nomic-embed-text` embeddings, see below), extracts short facts with source ids, and names what is still missing. A missing fact sends the graph back to the researcher (multi-hop), up to `max_hops`. |
| `approval` | `interrupt()`: the run pauses with the notes and sources. A human approves, asks for more research (feedback goes to the researcher) or rejects. Skipped with `--auto-approve` and in evaluation. |
| `writer` | Writes the answer or article draft from the notes and passages; every sentence carries its source ids. For an article it also writes a headline and a subtitle, which are verified like sentences (against every source the body cites); an unverified headline is replaced by the topic. On a revision it gets the verifier's reasons. |
| `verify` | One parallel branch per sentence (`Send`), two stages (`research/verifier.py`). **Stage 1, no model:** every number of the sentence must occur in the cited sources, and its names too (all of them when sentence and source share a language, half when they do not, since place names get translated). **Stage 2, the model:** a contradiction-oriented prompt asks for the evidence sentence word for word (`quote`), whether it is about the same subject, and `supports` / `contradicts` / `not_mentioned` as JSON. "Supported" needs `supports`, the right subject, a quote that really is in the source and that contains the sentence's numbers (and, same language, its names). The reason is built from these fields, so it always matches the outcome and quotes the source. No citation, unparseable answer or error means unsupported. |
| `verdict` | Deferred fan-in. Unsupported sentences go back to the writer with the reasons (up to `max_revisions`); after that they are **dropped** from the final text and listed as removed. |

**Sources and tools.** All sources are open: Wikipedia and Wikidata through the MediaWiki
Action API, arXiv through its public Atom API, and any page given with `--url`. Every request
goes through `research/http.py`: one request at a time per host with a minimum interval
(1 s; 3 s for arXiv and the Hugging Face API), retries with backoff on 429/5xx honouring
`Retry-After`, an identifying user agent (override with `RESEARCH_USER_AGENT`), and a disk
cache in `data/cache/http/` (git-ignored). Ordinary web pages are fetched **only if robots.txt
allows it** (fetched once per host; a missing robots.txt allows, an unreachable one blocks, per
RFC 9309). The documented APIs are called as APIs under their operators' API terms
(Wikimedia API etiquette, arXiv API terms), so the crawler rules of robots.txt are not
applied to them; note that `en.wikipedia.org/robots.txt` disallows `/w/` and
`export.arxiv.org/robots.txt` disallows everything for crawlers, so a strict crawler policy
would leave only `--url` pages.

**Persistence.** `ResearchSession(db_path=...)` compiles the graph with LangGraph's
`SqliteSaver`: the state of every thread (sources, notes, drafts, verdicts, step metrics) is
checkpointed after each step, so a paused or crashed session resumes from another process
with the same thread id. Without a database an in-memory saver is used.

**Tracing and cost.** Every node records a step with wall time, tool (network) time, LLM calls,
prompt and completion tokens as reported by Ollama, actual cost (0 with a local model) and the
cost of the same tokens at reference API prices (`research/llm.py`, `REFERENCE_PRICES`;
default `claude-haiku-4.5` at $1/$5 per million input/output tokens, also `gpt-4o-mini`;
illustrative list prices, check them before relying on them). The dashboard trace keeps the
existing contract unchanged (same keys and event types); the metrics appear at the end of each
`dettaglio`, and the verifier's score (supported claims × 10 / claims) is the `voto` of a
`voto_giudice` event. The structured step records are in the checkpoint and in `--report`.

### Running a research session

```bash
pip install -e '.[dev]'
ollama pull qwen3:8b

# Bohème article in Italian from it.wikipedia; pauses before the final draft
python -m research start "La storia del Teatro alla Scala e chi lo progettò" --thread scala
python -m research resume scala --feedback "cerca anche chi ha progettato l'edificio"
python -m research resume scala --approve --report runs/scala.json
python -m research status scala

# short factual answer in English, no pause, more backends and a page (robots.txt obeyed)
python -m research start "Who designed the Teatro alla Scala?" --kind answer \
  --language English --wiki-lang en --sources wikipedia,wikidata --auto-approve \
  --url https://www.example.org/some-page
```

State lives in `runs/research.sqlite` (`--db`), the trace in the dashboard file (`--trace-path`).

**Bohème article** (Italian draft, numbered sources, verification sheet; first try on a Mac,
in Italian, with a real result: [`docs/PROVA.md`](docs/PROVA.md)):

```bash
python -m research article --topic "Marinella Senatore"        # -> runs/articoli/marinella-senatore.md
python -m research article --from-queue path/to/review_queue.json --pick 2   # a boheme-scout candidate
```

It searches it.wikipedia first, then en.wikipedia and Wikidata (`--wiki-lang`, `--sources`),
reads the candidate's website from the queue when robots.txt allows it, and writes Markdown with
the body cited as `[1] [2]`, the numbered sources and one row per sentence with the verifier's
outcome and reason. `--review` pauses for approval of the notes as in `start`.

**Retrieval.** Passages (about 120 words) are ranked twice: by BM25-style term overlap and by
cosine similarity of `nomic-embed-text` embeddings from the local Ollama (`search_query:` /
`search_document:` prefixes); the two orders are merged by reciprocal rank fusion
(`research/retrieval.py`). Embeddings are cached in `data/cache/embeddings/` (git-ignored). If
the model is not installed, or a call fails, ranking falls back to the lexical order;
`--retrieval lexical` forces it.

### Evaluation of the verifier

A verifier that accepts everything is worthless, so it is measured on its own labelled set
(`research/verifier_eval.py`). From 80 HotpotQA rows (own seed 4242, disjoint from the
question subset) it takes a gold **supporting sentence** with its paragraph as evidence
(label: supported), and one **perturbed** claim per row (label: unsupported), cycling over:
a changed number, a name swapped with another name *from the same paragraph* (word matching
cannot see it), a name swapped with a distractor article's title, and the true sentence
checked against a distractor paragraph. 20 rows (40 claims) are dev, used while writing the
prompt and the stage-2 rules; the other 60 rows (120 claims) are test.

```bash
python -m research.verifier_eval build           # data/verifier/claims.json (git-ignored)
python -m research.verifier_eval run --split test
```

Results on the 120 test claims (`qwen3:8b`; 95% bootstrap intervals over claims, 2,000
resamples). Raw numbers: `eval/verifier_results.json`.

| Verifier | Precision (supported) | Recall (supported) | Accuracy | Reason matches outcome | LLM calls / claim |
|---|---:|---:|---:|---:|---:|
| First version (one free-form LLM judgement) | 0.68 [0.58, 0.78] | **1.00** | 0.77 [0.68, 0.84] | not checkable (free text) | 1.00 |
| Stage 1 only (numbers and names) | 0.73 [0.63, 0.83] | 0.98 | 0.81 [0.74, 0.88] | 100% | 0 |
| **Two stages** | **0.89 [0.82, 0.96]** | 0.98 [0.94, 1.00] | **0.93 [0.88, 0.98]** | **100%** | 0.68 |

Rejection rate of the unsupported claims, by perturbation (first version → two stages):
changed number 71% → 100%, name swapped inside the paragraph 10% → 70%, name from another
article 50% → 94%, wrong evidence 100% → 100%. One true sentence out of 60 was rejected.
The two-stage verifier is also cheaper: a third of the claims never reach the model.
"Reason matches outcome" is checked on every claim: a supported verdict's reason starts with
"Supported"/"Confermata" and quotes a passage that is really in the evidence; any other starts
with "Not supported"/"Non confermata". Limits: the perturbations are synthetic and single-edit;
paraphrased or partly true claims are harder, and the labels were not checked by hand (a swap
can occasionally produce a sentence that happens to be true).

### Evaluation: multi-agent graph vs single agent

**Data.** [HotpotQA](https://hotpotqa.github.io/) (Yang et al., EMNLP 2018; CC BY-SA 4.0),
distractor configuration, validation split (7,405 multi-hop questions with known answers and
gold supporting articles), read through the Hugging Face datasets-server API for
[`hotpotqa/hotpot_qa`](https://huggingface.co/datasets/hotpotqa/hotpot_qa). The systems do **not**
get HotpotQA's paragraphs: they search live Wikipedia with the tools above (open-domain setting).
`python -m research.dataset` draws 110 rows with `random.Random(2026)` (the first 40 are the
original subset, the others are appended with seed 2027) and splits them into **dev** (10
questions, the only ones looked at while writing the prompts) and **test** (100 held-out
questions, used only for the numbers below). The file goes to `data/hotpotqa/`
(git-ignored) and the download checks the split size, so a changed dataset is detected.

**Baseline.** One agent with the same model, tools and first-round retrieval budget: it plans
queries, searches once and writes the cited answer in a single prompt. No analyst, no
follow-up hops, no verifier.

**Metrics.** Exact match and F1 (HotpotQA's official normalisation); citation precision
(cited Wikipedia articles that are gold supporting articles) and recall (gold articles that
were cited), micro-averaged; share of drafted sentences kept by the verifier; time, LLM calls,
tokens and cost per question and per agent.

```bash
make research-eval     # = python -m research.dataset && python -m research.evaluate --split test (about 4 h)
python -m research.evaluate --split test --limit 5     # a quick sample
```

The summary (aggregates only) is written to `eval/research_results.json`; per-question details,
which contain the dataset's questions, go to `runs/research_eval_details.json` (git-ignored).
An interrupted evaluation resumes from that file.

**Results** on the **100 held-out test questions** (`qwen3:8b`, think off, `temperature=0`,
seed 0, hybrid retrieval; 95% intervals by bootstrap over questions, 2,000 resamples;
Apple Silicon Mac with Ollama shared with other jobs, so times are indicative). Raw numbers:
`eval/research_results.json` (hybrid) and `eval/research_results_lexical.json`. The
verifier is the two-stage one described above.

| Metric | Single agent (baseline) | Multi-agent graph | Difference (graph − baseline) |
|---|---:|---:|---:|
| Exact match | 33.0% [24, 42] | 35.0% [26, 44] | +2.0 pts [−5, +9] |
| F1 | 0.416 [0.33, 0.51] | 0.443 [0.35, 0.53] | +0.027 [−0.05, +0.10] |
| Citation precision | 57.0% [49, 65] | 63.0% [54, 71] | +5.9 pts [−1.2, +12.6] |
| Citation recall | 42.5% [36, 49] | 40.0% [33, 47] | −2.5 pts [−8, +3] |
| Sentences kept by the verifier | n/a | 64.4% | |
| Seconds / question | 15.6 | 111.0 | +95 s [+88, +103] |
| LLM calls / question | 2.0 | 10.6 | |
| Tokens / question | 1,967 | 11,891 | |
| Actual cost / question | $0 | $0 | |
| Cost / question at `claude-haiku-4.5` prices | $0.0026 | $0.0152 | +$0.0126 [+0.0114, +0.0138] |

**Reading it honestly: on answer accuracy the graph is not shown to be better than the
baseline.** The +2 points of exact match (27 questions right in both, 8 only with the graph,
6 only with the baseline) are well inside the interval; only time and cost differ clearly
(about 7x and 6x). The citation precision gain (+6 points) is suggestive, its interval
reaches 0. Earlier numbers on the first 30 questions (+6.7 EM, +5 points citation precision)
were noise. Where the graph pays off is elsewhere: every sentence of its drafts is checked, and
the stricter verifier removed 36% of the drafted sentences (46 answers fully verified, 38
partially, 16 with nothing left), which the baseline would have published unchecked.
Comparison questions are easy for both (70% vs 65% EM), bridge questions are hard
(26% vs 25%): the second hop is still where both systems fail.

Per agent and per question (graph): researcher 1.2 steps, analyst 1.2, writer 2.2 (a sentence
was sent back for a rewrite in most runs: the stricter verifier rejects more), verifier about 6
sentence checks.

**Does nomic-embed-text help?** Same 100 questions, same everything, only the passage ranking
changed (`--retrieval lexical` vs the default hybrid), paired bootstrap on the difference
(hybrid − lexical):

| System | Exact match | F1 | Citation precision | Citation recall |
|---|---:|---:|---:|---:|
| Graph, lexical | 35.0% | 0.406 | 62.1% | 36.0% |
| Graph, hybrid | 35.0% | 0.443 | 63.0% | 40.0% |
| Difference | 0.0 [−6, +6] | +0.036 [−0.03, +0.10] | +0.9 [−7, +8] | +4.0 pts [−0.5, +9] |
| Baseline, lexical | 30.0% | 0.375 | 56.6% | 43.0% |
| Baseline, hybrid | 33.0% | 0.416 | 57.0% | 42.5% |
| Difference | +3.0 [−3, +9] | +0.041 [−0.02, +0.11] | +0.5 [−6, +6] | −0.5 [−5, +4] |

Hybrid retrieval is a little better on F1 for both systems (+0.04) and on the graph's citation
recall (+4 points), consistently in sign but never outside the noise at this sample size, and it
costs one embedding pass per question (cached afterwards). It is kept as the default because it
does no harm and helps the Italian articles, where wording differs most from the sources; the
data do not prove a gain. (With lexical ranking the graph's EM edge over the baseline was
+5 points, interval [0, +11]; this also moves with the baseline's luck, which shows how fragile
differences of a few points are here.)

## Prova

Per generare un articolo Bohème con fonti numerate e scheda delle verifiche:

```bash
python -m research article --topic "Marinella Senatore"
```

Il Markdown viene scritto in `runs/articoli/marinella-senatore.md`. Per il controllo del
progetto esegui `bash scripts/check_v1.sh`.

## Numeri

Su 100 domande HotpotQA tenute fuori campione, il multi-agente ottiene exact match 35% contro
33% del baseline: differenza +2 punti, IC 95% da −5 a +9, non significativa. La precisione
delle citazioni è 63% contro 57% (`eval/research_results.json`).

## Limiti

Il vantaggio di exact match non è significativo; 100 domande lasciano intervalli ampi. La
valutazione misura risposte HotpotQA e precisione/recall delle citazioni, non la qualità
editoriale o la correttezza nel mondo reale degli articoli Bohème. Il verifier controlla le
frasi rispetto ai passaggi citati, non la catena di ragionamento né la risposta breve finale.

- **The judge is the same small model as the workers.** Scores are noisy and lenient. A
  stronger or separate judge model, or a rubric with reference answers, would be needed for real quality control.
- **Ollama parallelism depends on the server.** Ollama serves requests concurrently only up to
  `OLLAMA_NUM_PARALLEL` and the available memory. On a laptop, one 8B model gives a much smaller speed-up
  than the fake model shows (an earlier `qwen2.5-coder:7b` run measured 0.9x: no gain at all).
- **The fake model measures orchestration, not quality.** Its 100% acceptance only means the
  graph behaves as designed.
- **The failure demo is scripted.** `--fail-demo` targets job 1 on purpose. Real failures come
  from timeouts or low scores and go through the same retry path, which the flaky-model test covers.
- The original demo pipeline has no persistence (the research graph does: SQLite checkpoints);
  retries are immediate (no backoff); the planner always produces a flat list of jobs, with no dependencies between them.
- The trace is written once at the end of a run, not streamed live (the research session also
  saves it at each pause).
- Research agents: a small model (qwen3:8b) as researcher, analyst, writer **and** verifier,
  so the verifier shares the writer's blind spots; it checks each sentence against its cited
  passages, not the reasoning chain between sentences, and the final short answer is not
  verified on its own. Retrieval is hybrid (lexical + nomic-embed-text), whose gain over lexical alone is not significant at N=100. HotpotQA answers date from
  2017 Wikipedia while the tools read today's Wikipedia, so some gold answers are outdated
  (e.g. a parole date that has since changed) and article titles may have been renamed,
  which lowers both EM and citation precision for every system. 100 questions still give wide
  confidence intervals (about ±9 points on EM): treat differences of a few points as noise.
