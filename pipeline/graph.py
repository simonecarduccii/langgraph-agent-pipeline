"""LangGraph wiring: planner -> parallel workers <-> judge -> aggregator.

* Fan-out: the planner's conditional edge returns one ``Send("worker", ...)`` per job,
  so LangGraph runs the workers concurrently in the same super-step.
* Each branch carries its own payload (job, attempt, output) through ``Send``;
  the judge either re-sends the job to the worker (retry) or writes a final
  ``JobResult`` into the shared ``results`` list (reducer: ``operator.add``).
* Fan-in: ``aggregate`` is a deferred node, so it runs once, after every branch
  (including retried ones) has finished.
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send

from pipeline.judge import judge
from pipeline.llm import LLM
from pipeline.planner import plan
from pipeline.state import JobResult, JudgeInput, PipelineState, WorkerInput
from pipeline.trace import Trace

WORKER_PROMPT = """You are a worker agent contributing to a larger goal. Complete \
your task concisely (at most 120 words).
Goal: {goal}
Task: {task}
"""

FAIL_DEMO_JOB_ID = 1


def build_graph(llm: LLM, trace: Trace, *, fail_demo: bool = False, max_retries: int = 2,
                accept_threshold: int = 7, num_jobs: int = 3) -> CompiledStateGraph:
    """Compile the pipeline graph.

    With ``fail_demo`` the worker of job 1 crashes on its first attempt and then
    returns truncated output, so it exhausts the retry budget and degrades to a
    partial result.
    """

    def planner_node(state: PipelineState) -> dict:
        return {"jobs": plan(state["goal"], llm, trace, num_jobs)}

    def fan_out(state: PipelineState) -> list[Send]:
        return [Send("worker", WorkerInput(goal=state["goal"], job=job, attempt=0))
                for job in state["jobs"]]

    def worker_node(inp: WorkerInput) -> Command[Literal["judge"]]:
        job, agent = inp["job"], f"worker-{inp['job']['id']}"
        trace.emit("lavoro_avviato", agent,
                   f"attempt {inp['attempt'] + 1}: {job['description']}")
        output, error = "", None
        try:
            if fail_demo and job["id"] == FAIL_DEMO_JOB_ID:
                if inp["attempt"] == 0:
                    raise RuntimeError("simulated worker crash (--fail-demo)")
                output = "FAIL_DEMO: draft truncated before"
            else:
                output = llm.complete(WORKER_PROMPT.format(goal=inp["goal"],
                                                           task=job["description"]),
                                      role="worker")
            trace.emit("output", agent, output)
        except Exception as exc:  # noqa: BLE001 - any worker error is judged as score 0
            error = f"{type(exc).__name__}: {exc}"
            trace.emit("fallimento", agent, error)
        return Command(goto=Send("judge", JudgeInput(**inp, output=output, error=error)))

    def judge_node(inp: JudgeInput) -> Command[Literal["worker", "aggregate"]]:
        job, attempt = inp["job"], inp["attempt"]
        agent = f"worker-{job['id']}"
        if inp["error"]:
            score, reason = 0, f"No output: {inp['error']}"
        else:
            verdict = judge(llm, job["description"], inp["output"])
            score, reason = verdict.score, verdict.reason
        trace.emit("voto_giudice", "judge", f"{agent}: {reason}", score)
        accepted = score >= accept_threshold
        if not accepted and attempt < max_retries:
            trace.emit("retry", agent, f"score {score} < {accept_threshold}; "
                                       f"retry {attempt + 1}/{max_retries}")
            return Command(goto=Send("worker", WorkerInput(goal=inp["goal"], job=job,
                                                           attempt=attempt + 1)))
        if not accepted:
            trace.emit("fallimento", agent,
                       f"retry limit reached after {attempt + 1} attempts; "
                       "keeping partial result")
        result = JobResult(job_id=job["id"], description=job["description"],
                           output=inp["output"], score=score, reason=reason,
                           attempts=attempt + 1, accepted=accepted)
        return Command(update={"results": [result]}, goto="aggregate")

    def aggregate_node(state: PipelineState) -> dict:
        results = sorted(state.get("results", []), key=lambda r: r["job_id"])
        lines = []
        for r in results:
            body = r["output"].replace("\n", " ").strip() or "(no output)"
            tag = "" if r["accepted"] else f"PARTIAL (score {r['score']}/10) "
            lines.append(f"[{r['job_id']}] {tag}{body}")
        accepted = sum(r["accepted"] for r in results)
        trace.emit("output", "aggregator",
                   f"merged {len(results)} results: {accepted} accepted, "
                   f"{len(results) - accepted} partial")
        return {"final": "\n".join(lines)}

    graph = StateGraph(PipelineState)
    graph.add_node("planner", planner_node)
    graph.add_node("worker", worker_node)
    graph.add_node("judge", judge_node)
    graph.add_node("aggregate", aggregate_node, defer=True)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", fan_out, ["worker"])
    graph.add_edge("aggregate", END)
    return graph.compile()
