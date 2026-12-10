"""Benchmark harness: metrics, JSON output and chart, all offline."""

from __future__ import annotations

import json

import pytest

import bench.__main__ as bench_main
from bench import GOALS, evaluate
from pipeline.llm import FakeLLM


def test_goals_are_the_fixed_eval_set():
    assert len(GOALS) == 5 and GOALS[0] == "Plan a community vegetable garden"


def test_evaluate_metrics():
    seen = []
    m = evaluate(lambda: FakeLLM(0), goals=GOALS[:2], repeats=2, on_run=lambda *a: seen.append(a))
    assert m.acceptance == 1.0 and m.runs == 4 and m.jobs == 12 and m.retries_per_goal == 0
    assert len(seen) == 4
    demo = evaluate(lambda: FakeLLM(0), goals=GOALS[:1], fail_demo=True)
    assert demo.acceptance == pytest.approx(2 / 3) and demo.retries_per_goal == 2
    assert set(m.as_dict()) == {
        "acceptance",
        "seconds_per_goal",
        "retries_per_goal",
        "jobs",
        "runs",
    }


def test_evaluate_rejects_empty_config():
    with pytest.raises(ValueError, match="at least one"):
        evaluate(lambda: FakeLLM(0), goals=(), repeats=1)


def test_main_writes_results_and_chart(tmp_path, monkeypatch):
    before = tmp_path / "before.json"
    before.write_text(json.dumps({"fake": {"acceptance": 1.0, "seconds_per_goal": 0.3}}))
    monkeypatch.setattr(bench_main, "BEFORE_PATH", before)
    out, png = tmp_path / "r.json", tmp_path / "docs" / "b.png"
    argv = [
        "--no-ollama",
        "--repeats",
        "1",
        "--latency",
        "0",
        "--out",
        str(out),
        "--plot",
        str(png),
    ]
    assert bench_main.main(argv) == 0
    data = json.loads(out.read_text())
    assert data["after"]["fake"]["acceptance"] == 1.0
    assert data["after"]["fake_fail_demo"]["retries_per_goal"] == 2
    assert data["after"]["ollama"]["skipped"] == "--no-ollama"
    assert data["before"]["fake"]["seconds_per_goal"] == 0.3
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_ollama_row_skipped_when_unreachable():
    row = bench_main.run_ollama("qwen3:8b", "http://127.0.0.1:9")
    assert "not reachable" in row["skipped"]


def test_ollama_row_with_fake_server(fake_ollama):
    fake_ollama.answer = '{"score": 9, "reason": "good"}'
    row = bench_main.run_ollama("qwen3:8b", fake_ollama.url)
    assert row["think"] is False and row["acceptance"] == 1.0
