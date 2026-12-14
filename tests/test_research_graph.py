"""Research graph: multi-hop research, human approval, verification loop, persistence."""

from __future__ import annotations

import json

import pytest
from research_fakes import FakeTools, scripted

from pipeline.trace import EVENT_TYPES, Trace
from research.baseline import run_baseline
from research.graph import ResearchConfig
from research.runner import ResearchSession, summarize_steps

AUTO = ResearchConfig(auto_approve=True)


def session(tmp_path, llm=None, tools=None, config=AUTO, db=None):
    return ResearchSession(
        llm or scripted(),
        tools or FakeTools(),
        db_path=db,
        trace_path=tmp_path / "trace.json",
        config=config,
    )


def test_full_run_hops_verifies_and_revises(tmp_path):
    tools = FakeTools()
    with session(tmp_path, tools=tools) as s:
        out = s.start("Who founded the label that formed Alpha?", thread_id="t1")
    final = out.final
    assert not out.paused
    assert final["status"] == "verified" and final["answer"] == "Gamma Rossi"
    assert final["revisions"] == 1  # the Grammy sentence was sent back once
    assert [r["title"] for r in final["references"]] == ["Alpha (band)", "Beta Records"]
    assert "Grammy" not in final["text"] and "[S2]" in final["text"]
    assert tools.queries == ["Alpha", "fail query", "Beta Records"]  # two research hops

    events = json.loads((tmp_path / "trace.json").read_text())
    assert {e["type"] for e in events} <= EVENT_TYPES
    for event in events:
        assert set(event) == {"t", "type", "agente", "dettaglio"} | (
            {"voto"} if event["type"] == "voto_giudice" else set()
        )
    votes = [e["voto"] for e in events if e["type"] == "voto_giudice"]
    assert votes == [round(10 * 2 / 3, 1), 10.0]
    assert any(e["type"] == "fallimento" and "fail query" in e["dettaglio"] for e in events)
    assert any("LLM calls" in e["dettaglio"] and "tok" in e["dettaglio"] for e in events)

    agents = summarize_steps(out.steps)["per_agent"]
    assert agents["researcher"]["steps"] == 2 and agents["analyst"]["steps"] == 2
    assert agents["writer"]["steps"] == 2 and agents["verifier"]["steps"] == 5
    assert all(step["cost_usd"] == 0 for step in out.steps)
    # the Grammy sentence names something absent from its source: rejected by stage 1, no LLM call
    free = [s for s in out.steps if s["agent"] == "verifier" and s["llm_calls"] == 0]
    assert len(free) == 1 and free[0]["reference_cost_usd"] == 0
    assert all(s["reference_cost_usd"] > 0 for s in out.steps if s["llm_calls"])
    assert out.metrics["totals"]["llm_calls"] == 10


def test_pause_and_resume_from_a_new_process(tmp_path):
    db = tmp_path / "state.sqlite"
    config = ResearchConfig(auto_approve=False)
    with session(tmp_path, config=config, db=db) as first:
        out = first.start("Who founded the label that formed Alpha?", thread_id="x", kind="article")
    assert out.paused and out.final is None
    assert [n["fact"] for n in out.pending["notes"]][
        1
    ] == "Beta Records was founded by Gamma Rossi."
    assert {s["id"] for s in out.pending["sources"]} == {"S1", "S2"}

    llm = scripted()
    with session(tmp_path, llm=llm, config=config, db=db) as second:  # fresh objects, same DB
        assert second.status("x").paused
        done = second.resume("x", approved=True)
    assert done.final["status"] == "verified"
    assert not any("ROLE: researcher" in p for p in llm.prompts)  # research was not redone
    events = json.loads((tmp_path / "trace.json").read_text())
    agents = [e["agente"] for e in events]
    assert agents.index("researcher") < agents.index("human") < agents.index("writer")
    with (
        pytest.raises(ValueError, match="not waiting"),
        session(tmp_path, config=config, db=db) as third,
    ):
        third.resume("x", approved=True)


def test_human_feedback_and_rejection(tmp_path):
    config = ResearchConfig(auto_approve=False)
    tools = FakeTools()
    with session(tmp_path, tools=tools, config=config) as s:
        s.start("Who formed Alpha?", thread_id="a")
        again = s.resume("a", approved=False, feedback="look up Beta Records history")
        assert again.paused and tools.queries[-1] == "look up Beta Records history"
        stopped = s.resume("a", approved=False)
    assert stopped.final == {"status": "rejected", "answer": "", "text": "", "references": []}
    with pytest.raises(ValueError, match="already exists"), session(tmp_path, config=config) as s2:
        s2.start("q", thread_id="b")
        s2.start("q", thread_id="b")


def test_unsupported_claims_are_dropped_when_revisions_run_out(tmp_path):
    def stubborn_writer(prompt):
        return json.dumps(
            {
                "answer": "Gamma Rossi",
                "sentences": [
                    {"text": "Alpha was formed by Beta Records.", "sources": ["S1"]},
                    {"text": "Alpha won a Grammy.", "sources": ["S1"]},
                    {"text": "Uncited sentence.", "sources": []},
                ],
            }
        )

    llm = scripted(**{"ROLE: writer": stubborn_writer})
    with session(tmp_path, llm=llm, config=ResearchConfig(auto_approve=True, max_revisions=1)) as s:
        out = s.start("Who formed Alpha?", thread_id="t")
    final = out.final
    assert final["status"] == "partially_verified" and final["revisions"] == 1
    assert [c["text"] for c in final["dropped"]] == ["Alpha won a Grammy.", "Uncited sentence."]
    # the uncited sentence never reaches the model
    assert not any("Claim: Uncited" in p for p in llm.prompts)


def test_agent_failures_degrade_instead_of_crashing(tmp_path):
    def boom(prompt):
        raise RuntimeError("model down")

    llm = scripted(**{"ROLE: analyst": boom, "ROLE: writer": boom, "ROLE: verifier": boom})
    with session(tmp_path, llm=llm, config=ResearchConfig(auto_approve=True, max_hops=0)) as s:
        out = s.start("Who formed Alpha?", thread_id="t")
    assert out.final["status"] == "unverified" and out.final["text"] == ""
    events = json.loads((tmp_path / "trace.json").read_text())
    failed = {e["agente"] for e in events if e["type"] == "fallimento"}
    assert {"analyst", "writer"} <= failed


def test_verifier_errors_and_garbage_count_as_unsupported(tmp_path):
    for answer in ("not json", RuntimeError("down")):

        def verifier(prompt, answer=answer):
            if isinstance(answer, Exception):
                raise answer
            return answer

        llm = scripted(**{"ROLE: verifier": verifier})
        with session(
            tmp_path, llm=llm, config=ResearchConfig(auto_approve=True, max_revisions=0)
        ) as s:
            out = s.start("Who formed Alpha?", thread_id="t")
        assert out.final["status"] == "unverified" and len(out.final["dropped"]) == 3


def test_seed_urls_are_read_and_blocked_ones_reported(tmp_path):
    tools = FakeTools()
    with session(tmp_path, tools=tools) as s:
        out = s.start(
            "Who formed Alpha?",
            thread_id="t",
            seed_urls=["https://example.org/seed", "https://example.org/blocked"],
        )
    assert tools.read_urls == ["https://example.org/seed", "https://example.org/blocked"]
    # the seed page becomes S1, so the scripted writer's citations now point at the wrong
    # sources: stage 1 of the verifier catches it without asking the model
    assert out.final["status"] != "verified"
    assert any(c["stage"] == "anchors" and not c["supported"] for c in out.final["checks"])
    events = json.loads((tmp_path / "trace.json").read_text())
    assert any("robots.txt" in e["dettaglio"] for e in events if e["type"] == "fallimento")


def test_invalid_inputs(tmp_path):
    with session(tmp_path) as s:
        with pytest.raises(ValueError, match="non-empty"):
            s.start("  ", thread_id="t")
        with pytest.raises(ValueError, match="kind"):
            s.start("q", thread_id="t", kind="poem")
        with pytest.raises(ValueError, match="unknown thread"):
            s.status("nope")


def test_baseline_single_agent_has_no_verification(tmp_path):
    trace = Trace(tmp_path / "t.json")
    result = run_baseline("Who formed Alpha?", scripted(), FakeTools(), trace)
    assert result["status"] == "unverified"
    assert "Grammy" in result["text"]  # nobody checks it
    assert [s["agent"] for s in result["steps"]] == ["single-agent"]
    assert result["steps"][0]["llm_calls"] == 2
    assert [r["title"] for r in result["references"]] == ["Alpha (band)"]
