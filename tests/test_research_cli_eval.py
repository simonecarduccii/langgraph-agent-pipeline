"""CLI, dataset download and evaluation harness, all offline."""

from __future__ import annotations

import json
import runpy
import sys

import pytest
from research_fakes import FakeTools, scripted

from pipeline.trace import Trace
from research import cli, dataset, evaluate
from research.article import origin_label, render_markdown, slug
from research.graph import ResearchConfig
from research.http import FetchError
from research.retrieval import LexicalRetriever


@pytest.fixture
def offline_tools(monkeypatch):
    monkeypatch.setattr(cli, "Toolbox", lambda *a, **k: FakeTools())
    monkeypatch.setattr(evaluate, "Toolbox", lambda *a, **k: FakeTools())
    # never reach a real Ollama for embeddings from the test suite
    monkeypatch.setattr(cli, "make_retriever", lambda kind: LexicalRetriever())
    monkeypatch.setattr(evaluate, "make_retriever", lambda kind: LexicalRetriever())


def test_cli_start_pause_resume_status(tmp_path, offline_tools, capsys):
    common = ["--db", str(tmp_path / "s.sqlite"), "--trace-path", str(tmp_path / "t.json")]
    report = tmp_path / "report.json"
    assert (
        cli.main([*common, "start", "Chi ha fondato Alpha?", "--thread", "z"], llm=scripted()) == 0
    )
    out = capsys.readouterr()
    assert "PAUSED for approval" in out.out and "resume z --approve" in out.out
    assert "S2 Beta Records" in out.out and "LLM calls" in out.err
    assert (
        cli.main([*common, "--report", str(report), "resume", "z", "--approve"], llm=scripted())
        == 0
    )
    out = capsys.readouterr().out
    assert out.startswith("[verified] Gamma Rossi") and "[S2] Beta Records" in out
    saved = json.loads(report.read_text())
    assert saved["final"]["status"] == "verified" and saved["metrics"]["totals"]["llm_calls"] > 0
    assert cli.main([*common, "status", "z"], llm=scripted()) == 0
    assert cli.main([*common, "status", "nope"], llm=scripted()) == 2
    assert "unknown thread" in capsys.readouterr().err


def test_cli_auto_approve_reports_dropped_claims(tmp_path, offline_tools, capsys):
    def stubborn(prompt):
        return json.dumps(
            {
                "answer": "x",
                "sentences": [
                    {"text": "Alpha won a Grammy.", "sources": ["S1"]},
                    {"text": "Alpha was formed by Beta Records.", "sources": ["S1"]},
                ],
            }
        )

    args = ["--db", str(tmp_path / "s.sqlite"), "--trace-path", str(tmp_path / "t.json")]
    code = cli.main(
        [*args, "start", "q", "--auto-approve", "--kind", "answer"],
        llm=scripted(**{"ROLE: writer": stubborn}),
    )
    assert code == 0
    assert "removed, not supported by its source: Alpha won a Grammy." in capsys.readouterr().out


def test_cli_without_ollama(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    monkeypatch.setattr(cli.OllamaChat, "is_available", lambda self: False)
    assert cli.main(["--db", str(tmp_path / "s"), "start", "q"]) == 2
    assert "not reachable" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["research", "--db", str(tmp_path / "s"), "start", "q"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("research", run_name="__main__")
    assert exc.value.code == 2


ROWS = {
    7: {
        "id": "a",
        "question": "Q1?",
        "answer": "A1",
        "type": "bridge",
        "level": "hard",
        "supporting_facts": {
            "title": ["Alpha (band)", "Beta Records", "Alpha (band)"],
            "sent_id": [0, 0, 1],
        },
    },
}


class RowsFetcher:
    def __init__(self, total=dataset.TOTAL_ROWS, broken=False):
        self.total, self.broken, self.calls = total, broken, 0

    def get(self, url, kind="page"):
        self.calls += 1
        if self.broken:
            return "{}"
        offset = int(url.split("offset=")[1].split("&")[0])
        row = dict(ROWS[7], id=f"id{offset}", question=f"Question {offset}?")
        return json.dumps({"rows": [{"row": row}], "num_rows_total": self.total})


def test_dataset_download_is_seeded_and_split(tmp_path):
    path = tmp_path / "subset.json"
    subset = dataset.download(RowsFetcher(), path, dev_size=2, test_size=3, seed=1)
    again = dataset.download(
        RowsFetcher(), tmp_path / "again.json", dev_size=2, test_size=3, seed=1
    )
    assert subset["offsets"] == again["offsets"] == dataset.sample_offsets(dataset.TOTAL_ROWS, 5, 1)
    dev, test = dataset.load(path, "dev"), dataset.load(path, "test")
    assert len(dev) == 2 and len(test) == 3
    assert not {q["id"] for q in dev} & {q["id"] for q in test}  # held-out split is disjoint
    assert test[0]["supporting_titles"] == ["Alpha (band)", "Beta Records"]
    with pytest.raises(FetchError, match="dataset changed"):
        dataset.download(RowsFetcher(total=5), tmp_path / "x.json", dev_size=1, test_size=1)
    with pytest.raises(FetchError, match="unexpected"):
        dataset.download(RowsFetcher(broken=True), tmp_path / "x.json", dev_size=1, test_size=1)
    with pytest.raises(FileNotFoundError, match=r"research\.dataset"):
        dataset.load(tmp_path / "none.json")
    with pytest.raises(ValueError):
        dataset.load(path, "train")


def test_dataset_cli(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dataset, "PoliteFetcher", RowsFetcher)
    assert dataset.main(["--out", str(tmp_path / "s.json"), "--dev", "1", "--test", "2"]) == 0
    assert "1 dev + 2 test" in capsys.readouterr().out
    monkeypatch.setattr(dataset, "PoliteFetcher", lambda: RowsFetcher(broken=True))
    assert dataset.main(["--out", str(tmp_path / "s.json")]) == 1


QUESTIONS = [
    {
        "id": "q1",
        "question": "Who founded the label that formed Alpha?",
        "answer": "Gamma Rossi",
        "type": "bridge",
        "level": "hard",
        "supporting_titles": ["Alpha (band)", "Beta Records"],
    },
    {
        "id": "q2",
        "question": "Who formed Alpha?",
        "answer": "Beta Records",
        "type": "bridge",
        "level": "hard",
        "supporting_titles": ["Alpha (band)"],
    },
]


def test_evaluate_compares_against_baseline(tmp_path):
    seen = []
    results = evaluate.evaluate(
        QUESTIONS, scripted(), FakeTools(), trace=Trace(tmp_path / "t.json"), on_record=seen.append
    )
    multi = evaluate.aggregate(results["multi_agent"])
    base = evaluate.aggregate(results["baseline"])
    assert len(seen) == 4
    assert multi["exact_match"] == 0.5 and multi["citation_precision"] == 0.75
    assert multi["supported_claim_rate"] == 1.0
    assert base["supported_claim_rate"] == 1.0  # nothing is dropped without a verifier
    assert multi["llm_calls_per_question"] > base["llm_calls_per_question"]
    assert set(multi["per_agent_per_question"]) == {"researcher", "analyst", "writer", "verifier"}
    assert multi["cost_usd_per_question"] == 0 and multi["reference_cost_usd_per_question"] > 0
    assert evaluate.aggregate([]) == {"questions": 0}
    # finished records are reused, unknown systems and human-in-the-loop configs refused
    details = {f"baseline:{q['id']}": results["baseline"][i] for i, q in enumerate(QUESTIONS)}
    again = evaluate.evaluate(
        QUESTIONS,
        scripted(),
        FakeTools(),
        systems=["baseline"],
        details=details,
        trace=Trace(tmp_path / "t.json"),
    )
    assert again["baseline"] == results["baseline"]
    with pytest.raises(ValueError):
        evaluate.evaluate(QUESTIONS, scripted(), FakeTools(), systems=["oracle"])
    with pytest.raises(ValueError):
        evaluate.evaluate(QUESTIONS, scripted(), FakeTools(), config=ResearchConfig())


def test_evaluate_records_errors_per_question(tmp_path):
    def boom(prompt):
        raise RuntimeError("down")

    results = evaluate.evaluate(
        QUESTIONS[:1],
        scripted(**{"ROLE: researcher": boom}),
        FakeTools(),
        systems=["baseline"],
        trace=Trace(tmp_path / "t.json"),
    )
    record = results["baseline"][0]
    assert record["error"] == "RuntimeError: down" and record["em"] == 0
    assert evaluate.aggregate(results["baseline"])["errors"] == 1


def test_evaluate_cli(monkeypatch, tmp_path, offline_tools, capsys):
    path = tmp_path / "subset.json"
    path.write_text(json.dumps({"dev": QUESTIONS, "test": QUESTIONS}))
    llm = scripted()
    llm.is_available = lambda: True
    llm.base_url = "http://127.0.0.1:9"
    monkeypatch.setattr(evaluate, "OllamaChat", lambda *a: llm)
    monkeypatch.chdir(tmp_path)
    out, details = tmp_path / "sum.json", tmp_path / "details.json"
    args = ["--data", str(path), "--out", str(out), "--details", str(details), "--limit", "1"]
    assert evaluate.main(args) == 0
    summary = json.loads(out.read_text())
    assert summary["systems"]["multi_agent"]["questions"] == 1
    assert QUESTIONS[0]["question"] not in out.read_text()  # dataset text stays in runs/
    assert "[baseline] q1" in capsys.readouterr().out
    assert evaluate.main([*args, "--model", "qwen3:8b"]) == 0  # resumes from details
    llm.is_available = lambda: False
    assert evaluate.main(args) == 2


QUEUE = {
    "schema_version": "1.0",
    "items": [
        {
            "id": "wikidata:Q1",
            "name": "Alpha",
            "reasons_it": ["lavora con fotografia"],
            "details": {"website": "https://example.org/seed"},
        },
        {"id": "wikidata:Q2", "name": "Beta Records", "details": {}},
    ],
}


def test_cli_article_from_topic_and_queue(tmp_path, offline_tools, capsys):
    common = ["--db", str(tmp_path / "s.sqlite"), "--trace-path", str(tmp_path / "t.json")]
    out = tmp_path / "bozza.md"
    assert (
        cli.main([*common, "article", "--topic", "Alpha", "--out", str(out)], llm=scripted()) == 0
    )
    text = out.read_text()
    assert text.startswith("# Gamma Rossi")
    assert "## Fonti" in text and "1. [Alpha (band)](https://example.org/alpha)" in text
    assert "## Scheda delle verifiche" in text and "| confermata |" in text
    assert "**tolta**" not in text  # the Grammy sentence was revised away
    assert "Bozza con fonti" in capsys.readouterr().out

    queue = tmp_path / "review_queue.json"
    queue.write_text(json.dumps(QUEUE))
    out2 = tmp_path / "q.md"
    args = [*common, "article", "--from-queue", str(queue), "--pick", "alpha", "--out", str(out2)]
    assert cli.main(args, llm=scripted()) == 0
    assert (
        "Candidatura dalla coda di boheme-scout: Alpha. lavora con fotografia" in out2.read_text()
    )
    for pick in ("9", "nobody"):
        bad = [*common, "article", "--from-queue", str(queue), "--pick", pick]
        assert cli.main(bad, llm=scripted()) == 2
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    assert cli.main([*common, "article", "--from-queue", str(empty)], llm=scripted()) == 2


def test_cli_article_review_then_resume_writes_draft(tmp_path, offline_tools):
    common = ["--db", str(tmp_path / "s.sqlite"), "--trace-path", str(tmp_path / "t.json")]
    start = [*common, "article", "--topic", "Alpha", "--review", "--thread", "r"]
    assert cli.main(start, llm=scripted()) == 0
    out = tmp_path / "r.md"
    assert cli.main([*common, "resume", "r", "--approve", "--out", str(out)], llm=scripted()) == 0
    assert "Scheda delle verifiche" in out.read_text()


def test_article_markdown_lists_dropped_sentences():
    final = {
        "answer": "Titolo",
        "all_references": [
            {"id": "S1", "title": "A", "url": "https://it.wikipedia.org/wiki/A"},
            {"id": "S2", "title": "B", "url": "https://www.wikidata.org/wiki/Q2"},
        ],
        "checks": [
            {"text": "Vero | sì.", "sources": ["S1"], "supported": True, "reason": "ok"},
            {"text": "Falso.", "sources": ["S2"], "supported": False, "reason": "non c'è"},
            {"text": "Senza fonte.", "sources": [], "supported": False, "reason": "nessuna"},
        ],
    }
    md = render_markdown("Tema", final, model="m")
    assert "Vero | sì. [1]" in md and "Falso." not in md.split("## Fonti")[0]
    assert "2. [B](https://www.wikidata.org/wiki/Q2), Wikidata" in md
    assert "| 2 | frase | Falso. | [2] | **tolta** | non c'è |" in md
    assert "| 3 | frase | Senza fonte. | [senza fonte] |" in md
    assert "1 su 3" in md
    empty = render_markdown("Tema", {"checks": []}, model="m")
    assert "nessuna frase ha superato" in empty and "(nessuna)" in empty
    assert origin_label("https://export.arxiv.org/abs/1") == "arXiv"
    assert origin_label("https://example.org/x") == "example.org"
    assert slug("Marinella Senatore!") == "marinella-senatore" and slug("!!") == "articolo"
