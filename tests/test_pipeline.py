"""Offline tests: every test uses the deterministic FakeLLM (no network)."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from pipeline import Pipeline
from pipeline.cli import main
from pipeline.judge import heuristic_verdict, judge, parse_verdict
from pipeline.llm import FakeLLM
from pipeline.planner import parse_plan
from pipeline.trace import EVENT_TYPES, Trace


class FlakyLLM(FakeLLM):
    """Fails the first worker call for one task, then behaves."""

    def __init__(self, failing_task: str) -> None:
        super().__init__(latency=0.0)
        self.failing_task = failing_task
        self.failed = False

    def complete(self, prompt, role):
        if role == "worker" and self.failing_task in prompt and not self.failed:
            self.failed = True
            raise TimeoutError("model timed out")
        return super().complete(prompt, role)


def test_workers_run_in_parallel(tmp_path):
    llm = FakeLLM(latency=0.2)
    run = Pipeline(llm, trace_path=tmp_path / "t.json").run("demo")
    assert llm.max_active == 3  # all three worker calls overlapped
    # planner + 3 workers + 3 judges sequentially would be 7 x 0.2 s = 1.4 s;
    # in parallel it is 3 super-steps (planner, workers, judges) = 0.6 s.
    assert run.seconds < 1.0
    assert all(r["accepted"] for r in run.results)


def test_sequential_baseline_is_slower(tmp_path):
    llm = FakeLLM(latency=0.05)
    run = Pipeline(llm, trace_path=tmp_path / "t.json", max_concurrency=1).run("demo")
    assert llm.max_active == 1
    assert run.seconds >= 7 * 0.05


def test_judge_rejects_then_retry_succeeds(tmp_path):
    p = Pipeline(FlakyLLM("Draft recommendations"), trace_path=tmp_path / "t.json")
    run = p.run("demo")
    assert p.trace.count("retry") == 1
    assert [e["voto"] for e in p.events if e["type"] == "voto_giudice"].count(0) == 1
    assert all(r["accepted"] for r in run.results)
    assert {r["job_id"]: r["attempts"] for r in run.results} == {0: 1, 1: 2, 2: 1}


def test_failure_beyond_retry_limit_degrades(tmp_path):
    p = Pipeline(fail_demo=True, trace_path=tmp_path / "t.json", max_retries=2)
    run = p.run("demo")
    failed = [r for r in run.results if not r["accepted"]]
    assert len(failed) == 1 and failed[0]["job_id"] == 1 and failed[0]["attempts"] == 3
    assert p.trace.count("retry") == 2
    # one crash on attempt 1 + one "retry limit reached"
    assert p.trace.count("fallimento") == 2
    lines = run.final.splitlines()
    assert len(lines) == 3 and "PARTIAL" in lines[1] and "FAIL_DEMO" in lines[1]


def test_zero_retries_keeps_partial_result(tmp_path):
    p = Pipeline(fail_demo=True, trace_path=tmp_path / "t.json", max_retries=0)
    run = p.run("demo")
    assert p.trace.count("retry") == 0
    assert "PARTIAL" in run.final and "(no output)" in run.final


def test_trace_matches_dashboard_contract(tmp_path):
    path = tmp_path / "trace.json"
    Pipeline(fail_demo=True, trace_path=path).run("demo")
    events = json.loads(path.read_text())
    assert isinstance(events, list) and events
    assert {e["type"] for e in events} == EVENT_TYPES  # fail-demo exercises every type
    for event in events:
        expected = {"t", "type", "agente", "dettaglio"}
        if event["type"] == "voto_giudice":
            expected.add("voto")
            assert isinstance(event["voto"], (int, float)) and 0 <= event["voto"] <= 10
        assert set(event) == expected
        datetime.fromisoformat(event["t"])
        assert isinstance(event["agente"], str) and isinstance(event["dettaglio"], str)


def test_trace_save_is_atomic(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text("old")
    trace = Trace(path)
    trace.emit("piano", "planner", "goal")
    trace.save()
    assert json.loads(path.read_text())[0]["type"] == "piano"
    assert [p.name for p in tmp_path.iterdir()] == ["trace.json"]  # no temp left over


def test_trace_rejects_unknown_type(tmp_path):
    with pytest.raises(ValueError):
        Trace(tmp_path / "t.json").emit("done", "x", "y")


def test_judge_and_parsers():
    assert heuristic_verdict("A useful, complete answer").score >= 7
    assert heuristic_verdict("FAIL_DEMO: cut").score < 7
    assert parse_verdict('Sure: {"score": 14, "reason": "great"}').score == 10
    assert parse_verdict("no json") is None
    assert judge(FakeLLM(latency=0), "t", "").score == 0
    assert parse_plan("Plan:\n1. a\n2) b\n- c\nnote", 3) == ["a", "b", "c"]


def test_cli(tmp_path, capsys):
    path = tmp_path / "trace.json"
    assert main(["demo goal", "--fake-llm", "--fail-demo", "--trace-path", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Completed:" in out and "PARTIAL" in out
    assert json.loads(path.read_text())
