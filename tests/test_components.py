"""Unit tests for judge, planner, graph validation, runner, trace and CLI edge cases."""

from __future__ import annotations

import json
import runpy
import sys

import pytest

from pipeline import Pipeline
from pipeline.cli import main
from pipeline.graph import build_graph, worker_prompt
from pipeline.judge import judge, parse_verdict, precheck
from pipeline.llm import FakeLLM, Role
from pipeline.planner import FALLBACK_TEMPLATES, plan
from pipeline.trace import Trace


class ScriptedLLM:
    """Returns a fixed answer (or raises) and counts calls per role."""

    def __init__(self, answer: str = "", error: Exception | None = None) -> None:
        self.answer, self.error = answer, error
        self.calls: list[Role] = []

    def complete(self, prompt: str, role: Role) -> str:
        self.calls.append(role)
        if self.error:
            raise self.error
        return self.answer


def test_precheck_skips_the_model_for_hopeless_output():
    llm = ScriptedLLM('{"score": 10, "reason": "great"}')
    assert judge(llm, "t", "   ").score == 0
    truncated = judge(llm, "t", "FAIL_DEMO: cut")
    assert truncated.score == 2 and truncated.reason.startswith("(pre-check)")
    assert judge(llm, "t", "short").score == 2
    assert llm.calls == []  # no LLM call spent on any of them
    assert precheck("A complete and useful answer") is None
    assert judge(llm, "t", "A complete and useful answer").score == 10
    assert llm.calls == ["judge"]


def test_judge_falls_back_to_heuristic():
    output = "A complete and useful answer"
    down = judge(ScriptedLLM(error=TimeoutError("judge down")), "t", output)
    garbage = judge(ScriptedLLM("I think it is fine"), "t", output)
    for verdict in (down, garbage):
        assert verdict.score == 8 and verdict.reason.startswith("(heuristic)")


@pytest.mark.parametrize(
    "text", ['{"score": "NaN"}', '{"score": "inf"}', '{"reason": "x"}', '{"score": [1]}']
)
def test_parse_verdict_rejects_bad_scores(text):
    assert parse_verdict(text) is None


def test_parse_verdict_clamps_and_defaults_reason():
    verdict = parse_verdict('{"score": -3}')
    assert verdict is not None and verdict.score == 0 and verdict.reason == "n/a"


def test_planner_backend_error_uses_fallback(tmp_path):
    trace = Trace(tmp_path / "t.json")
    jobs = plan("g", ScriptedLLM(error=ConnectionError("down")), trace, num_jobs=3)
    assert [j["description"] for j in jobs] == [t.format(goal="g") for t in FALLBACK_TEMPLATES]
    assert trace.count("fallimento") == 1


def test_planner_unparseable_answer_uses_fallback(tmp_path):
    jobs = plan("g", ScriptedLLM("just prose"), Trace(tmp_path / "t.json"), num_jobs=2)
    assert len(jobs) == 2 and jobs[0]["description"].startswith("Research")


def test_planner_single_job(tmp_path):
    jobs = plan("g", ScriptedLLM("1. only task"), Trace(tmp_path / "t.json"), num_jobs=1)
    assert jobs == [{"id": 0, "description": "only task"}]


def test_retry_prompt_carries_judge_feedback():
    base = {"goal": "g", "job": {"id": 0, "description": "d"}, "attempt": 0, "feedback": ""}
    assert "rejected" not in worker_prompt(base)  # type: ignore[arg-type]
    retry = {**base, "attempt": 1, "feedback": "too vague"}
    assert "rejected your previous attempt: too vague" in worker_prompt(retry)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"), [({"max_retries": -1}, "max_retries"), ({"num_jobs": 0}, "num_jobs")]
)
def test_build_graph_validates_arguments(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_graph(FakeLLM(0), Trace(tmp_path / "t.json"), **kwargs)


def test_run_rejects_empty_goal(tmp_path):
    with pytest.raises(ValueError, match="goal"):
        Pipeline(FakeLLM(0), trace_path=tmp_path / "t.json").run("  ")


def test_trace_needs_score_for_judge_events(tmp_path):
    with pytest.raises(ValueError, match="score"):
        Trace(tmp_path / "t.json").emit("voto_giudice", "judge", "x")


def test_trace_save_failure_leaves_no_temp_file(tmp_path, monkeypatch):
    trace = Trace(tmp_path / "t.json")
    trace.emit("piano", "planner", "g")

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("pipeline.trace.os.replace", boom)
    with pytest.raises(OSError, match="disk full"):
        trace.save()
    assert list(tmp_path.iterdir()) == []


def test_cli_rejects_bad_numbers(capsys):
    for argv in (["g", "--jobs", "0"], ["g", "--max-retries", "-1"]):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
    assert "must be" in capsys.readouterr().err


def test_cli_rejects_empty_goal(capsys):
    assert main(["  ", "--fake-llm"]) == 2
    assert "must not be empty" in capsys.readouterr().err


def test_cli_reports_missing_ollama(capsys):
    assert main(["g", "--ollama-url", "http://127.0.0.1:9"]) == 2
    assert "--fake-llm" in capsys.readouterr().err


def test_cli_with_ollama_backend(fake_ollama, tmp_path, capsys):
    fake_ollama.answer = "1. first\n2. second"
    path = tmp_path / "t.json"
    argv = ["g", "--model", "qwen3:8b", "--ollama-url", fake_ollama.url, "--trace-path", str(path)]
    assert main(argv) == 0
    assert "jobs accepted" in capsys.readouterr().err
    assert json.loads(path.read_text())


def test_python_dash_m_pipeline(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.json"
    monkeypatch.setattr(sys, "argv", ["pipeline", "g", "--fake-llm", "--trace-path", str(path)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("pipeline", run_name="__main__")
    assert exc.value.code == 0
    assert "Completed:" in capsys.readouterr().out
