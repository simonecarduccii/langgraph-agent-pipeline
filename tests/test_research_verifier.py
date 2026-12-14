"""Two-stage verifier, labelled claim set, hybrid retrieval and bootstrap statistics."""

from __future__ import annotations

import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from research import verifier_eval as ve
from research.llm import Completion, ScriptedLLM
from research.retrieval import (
    EmbeddingError,
    HybridRetriever,
    LexicalRetriever,
    OllamaEmbedder,
    cosine,
    make_retriever,
)
from research.stats import bootstrap, differences, intervals, paired_difference
from research.text import Passage
from research.verifier import (
    anchor_check,
    check_claim,
    fold,
    grounded,
    legacy_check,
    llm_check,
    names,
    numbers,
    reason_for,
)

EVIDENCE = (
    "Marinella Senatore (born 1977 in Cava de' Tirreni) is an Italian artist. "
    "In 2023 she exhibited at Villa Stuck, Munich. Her show We Rise by Lifting Others "
    "was curated by Arturo Galansino in 2020."
)


class Answer:
    """Replays a fixed model answer and counts calls."""

    def __init__(self, payload: object) -> None:
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self.calls = 0

    def ask(self, prompt: str, max_tokens: int) -> Completion:
        self.calls += 1
        return Completion(self.text, 10, 5, 0.0)


def run(claim: str, payload: object, language: str = "en", evidence: str = EVIDENCE):
    asker = Answer(payload)
    check = check_claim(
        asker,
        claim,
        evidence=evidence,
        full_text=evidence,
        subject="Marinella Senatore",
        language=language,
    )
    return check, asker.calls


def test_stage_one_rejects_wrong_numbers_and_names_without_the_model():
    check, calls = run("She exhibited at Villa Stuck in 2024.", {"relation": "supports"})
    assert (check.supported, check.relation, check.stage, calls) == (
        False,
        "missing_number",
        "anchors",
        0,
    )
    assert check.reason == "Not supported: numbers absent from the cited sources: 2024."
    check, calls = run("She won the Turner Prize at Tate Britain.", {})
    assert check.relation == "missing_names" and "Turner" in check.reason and calls == 0
    # translated place names still pass when most names match (Villa Stuck)
    assert anchor_check("Ha esposto nel 2023 a Villa Stuck a Monaco.", EVIDENCE) is None
    check, _ = run("x", {}, evidence="")
    assert check.relation == "no_source"


@pytest.mark.parametrize(
    ("payload", "relation", "supported"),
    [
        (
            {
                "quote": "In 2023 she exhibited at Villa Stuck, Munich.",
                "subject_ok": True,
                "relation": "supports",
            },
            "supports",
            True,
        ),
        (
            {
                "quote": "Her show ... was curated by Arturo Galansino",
                "subject_ok": False,
                "relation": "supports",
            },
            "wrong_subject",
            False,
        ),
        (
            {
                "quote": "an invented sentence about the moon",
                "subject_ok": True,
                "relation": "supports",
            },
            "ungrounded_quote",
            False,
        ),
        (
            {"quote": "In 2023 she exhibited at Villa Stuck, Munich.", "relation": "contradicts"},
            "contradicts",
            False,
        ),
        ({"quote": "", "relation": "contradicts"}, "not_mentioned", False),
        ({"relation": "not_mentioned"}, "not_mentioned", False),
        ({"relation": "maybe"}, "unparseable", False),
        ("not json", "unparseable", False),
    ],
)
def test_stage_two_outcome_and_reason_always_agree(payload, relation, supported):
    for language, positive in (("en", "Supported"), ("Italian", "Confermata")):
        check, calls = run("She exhibited at Villa Stuck in 2023.", payload, language)
        assert (check.relation, check.supported, check.stage, calls) == (
            relation,
            supported,
            "llm",
            1,
        )
        assert check.reason.startswith(positive) is supported
        assert check.reason.startswith(("Not supported", "Non confermata")) is not supported
        if supported:
            assert "Villa Stuck" in check.reason and grounded(check.quote, EVIDENCE)


def test_reason_quotes_are_shortened_and_helpers():
    long = "word " * 80
    assert reason_for("supports", quote=long, language="it").endswith("...».")
    assert numbers("10,000 years, 3.5 m and 2025") == {"10000", "3.5", "2025"}
    assert names("Founded in 1990 by Gamma Rossi in Milan.") == ["Gamma", "Rossi", "Milan"]
    assert names("Marinella Senatore ha esposto.")[:2] == ["Marinella", "Senatore"]
    assert fold("Città") == "citta"
    assert not grounded("", EVIDENCE)
    asker = Answer({"supported": True, "reason": "fine"})
    assert legacy_check(asker, "c", "e").supported
    assert not legacy_check(Answer("??"), "c", "e").supported
    check = llm_check(
        Answer({"relation": "supports", "quote": "Arturo Galansino in 2020", "subject_ok": True}),
        "c",
        EVIDENCE,
        subject="s",
    )
    assert check.supported


ROW = {
    "id": "r1",
    "context": {
        "title": ["Alpha (band)", "Gamma", "Delta"],
        "sentences": [
            [
                "Alpha is a rock band formed by Beta Records in 2001 in Milan.",
                " It toured with Omega.",
            ],
            ["Gamma is a city in Italy with a long history."],
            ["Delta Airlines flies to many places in America."],
        ],
    },
    "supporting_facts": {"title": ["Alpha (band)"], "sent_id": [0]},
}


def test_labelled_claims_cover_every_perturbation():
    rng = random.Random(0)
    kinds = {}
    for index in range(4):
        made = ve.claims_from_row(ROW, index, rng)
        assert made[0]["label"] is True and made[0]["kind"] == "original"
        assert made[1]["label"] is False and made[1]["id"] == f"r1:{made[1]['kind']}"
        kinds[made[1]["kind"]] = made[1]
    assert set(kinds) == set(ve.PERTURBATIONS)
    assert kinds["number"]["claim"] != ROW["context"]["sentences"][0][0]
    assert kinds["wrong_evidence"]["evidence"] != kinds["number"]["evidence"]
    assert (
        ve.claims_from_row(
            {**ROW, "supporting_facts": {"title": ["Gamma"], "sent_id": [5]}}, 0, rng
        )
        == []
    )
    assert ve.perturb("number", "no digits here", "p", [], rng) is None
    assert ve.perturb("swap_inside", "lower case only", "p", [], rng) is None
    assert ve.perturb("swap_outside", "Alpha rocks", "Alpha", [], rng) is None
    assert ve.perturb("wrong_evidence", "Alpha", "p", [], rng) is None
    assert ve.spans("He met The Rolling Stones in London.") == ["The Rolling Stones", "London"]
    offsets = ve.claim_offsets(5)
    assert len(set(offsets)) == 5 and offsets == ve.claim_offsets(5)


class RowsFetcher:
    def get(self, url, kind="page"):
        return json.dumps({"rows": [{"row": ROW}], "num_rows_total": 7405})


def scripted_verifier(prompt: str):
    if "ROLE: verifier" not in prompt:
        return "{}"
    claim = prompt.split("Claim:")[1].split("\n", maxsplit=1)[0].strip()
    evidence = prompt.split("Evidence:")[1]
    if '"supported"' in prompt:  # legacy prompt: accepts everything
        return json.dumps({"supported": True, "reason": "looks fine"})
    if claim in evidence:
        return json.dumps({"quote": claim, "subject_ok": True, "relation": "supports"})
    return json.dumps({"quote": "", "subject_ok": True, "relation": "not_mentioned"})


def test_verifier_evaluation_end_to_end(tmp_path, monkeypatch, capsys):
    path = tmp_path / "claims.json"
    monkeypatch.setattr(ve, "PoliteFetcher", RowsFetcher)
    assert ve.main(["build", "--out", str(path), "--rows", "4"]) == 0
    assert "wrote 8 labelled claims" in capsys.readouterr().out
    llm = ScriptedLLM({"ROLE: verifier": scripted_verifier})
    out, details = tmp_path / "sum.json", tmp_path / "det.json"
    args = [
        "run",
        "--claims",
        str(path),
        "--split",
        "all",
        "--out",
        str(out),
        "--details",
        str(details),
        "--bootstrap",
        "200",
    ]
    assert ve.main(args, llm=llm) == 0
    summary = json.loads(out.read_text())["verifiers"]
    legacy, two = summary["legacy"], summary["two_stage"]
    assert legacy["precision_supported"][0] == 0.5  # accepts the perturbed claims too
    assert two["precision_supported"][0] == 1.0 and two["recall_supported"][0] == 1.0
    assert two["reason_agrees_with_outcome"] == 1.0 and legacy["reason_agrees_with_outcome"] is None
    assert two["llm_calls_per_claim"] < legacy["llm_calls_per_claim"]  # stage 1 saves calls
    assert summary["anchors_only"]["llm_calls_per_claim"] == 0
    assert ve.summarize([]) == {"claims": 0}
    with pytest.raises(ValueError):
        ve.evaluate([], llm, systems=["oracle"])
    with pytest.raises(FileNotFoundError):
        ve.load(tmp_path / "none.json")
    assert len(ve.load(path, "dev")) == 8


def test_verifier_eval_cli_errors(tmp_path, monkeypatch):
    class Broken:
        def get(self, url, kind="page"):
            return "{}"

    monkeypatch.setattr(ve, "PoliteFetcher", Broken)
    assert ve.main(["build", "--out", str(tmp_path / "c.json")]) == 1
    (tmp_path / "c.json").write_text(json.dumps({"items": []}))
    monkeypatch.setattr(ve.OllamaChat, "is_available", lambda self: False)
    assert ve.main(["run", "--claims", str(tmp_path / "c.json")]) == 2


class FakeEmbedder:
    def __init__(self, fail=False):
        self.fail = fail

    def embed(self, texts):
        if self.fail:
            raise EmbeddingError("down")
        # one dimension per keyword: "jazz" and "opera"
        return [[t.count("jazz") + 0.01, t.count("opera") + 0.01] for t in texts]


def test_hybrid_retrieval_fuses_embedding_order():
    pool = [
        Passage("S1", 1, "a text about opera houses and opera singers"),
        Passage("S2", 1, "jazz clubs jazz bands jazz records"),
        Passage("S3", 1, "unrelated words entirely"),
    ]
    assert HybridRetriever(FakeEmbedder()).rank("jazz", pool, 1)[0].source_id == "S2"
    broken = HybridRetriever(FakeEmbedder(fail=True))
    assert broken.rank("opera", pool, 1)[0].source_id == "S1" and broken.failures == 1
    assert HybridRetriever(FakeEmbedder()).rank("x", [], 3) == []
    assert LexicalRetriever().rank("opera", pool, 1)[0].source_id == "S1"
    assert cosine([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        make_retriever("vector")
    assert isinstance(make_retriever("lexical"), LexicalRetriever)


@pytest.fixture
def embed_server():
    state = {"requests": [], "status": 200, "models": ["nomic-embed-text:latest"]}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"models": [{"name": m} for m in state["models"]]})

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(data)
            if state["status"] != 200:
                return self._send(state["status"], {})
            self._send(200, {"embeddings": [[float(len(t)), 1.0] for t in data["input"]]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state["url"] = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield state
    server.shutdown()
    server.server_close()


def test_ollama_embedder_batches_and_caches(embed_server, tmp_path):
    emb = OllamaEmbedder(base_url=embed_server["url"], cache_dir=tmp_path, batch=2)
    assert emb.is_available()
    assert emb.embed(["aa", "b", "ccc", "aa"]) == [[2.0, 1.0], [1.0, 1.0], [3.0, 1.0], [2.0, 1.0]]
    assert (
        len(embed_server["requests"]) == 2
        and embed_server["requests"][0]["model"] == "nomic-embed-text"
    )
    again = OllamaEmbedder(base_url=embed_server["url"], cache_dir=tmp_path)
    assert again.embed(["ccc"]) == [[3.0, 1.0]] and len(embed_server["requests"]) == 2
    (tmp_path / "nomic-embed-text.jsonl").write_text(
        "garbage\n" + (tmp_path / "nomic-embed-text.jsonl").read_text()
    )
    assert OllamaEmbedder(base_url=embed_server["url"], cache_dir=tmp_path).embed(["b"]) == [
        [1.0, 1.0]
    ]
    embed_server["status"] = 500
    with pytest.raises(EmbeddingError):
        OllamaEmbedder(base_url=embed_server["url"], cache_dir=None).embed(["new"])
    embed_server["models"] = []
    assert not OllamaEmbedder(base_url=embed_server["url"]).is_available()
    assert not OllamaEmbedder(base_url="http://127.0.0.1:9").is_available()
    assert isinstance(
        make_retriever("hybrid", OllamaEmbedder(base_url="http://127.0.0.1:9")), LexicalRetriever
    )
    embed_server["models"] = ["nomic-embed-text:latest"]
    assert isinstance(
        make_retriever("hybrid", OllamaEmbedder(base_url=embed_server["url"])), HybridRetriever
    )


def test_bootstrap_intervals_cover_the_point_estimate():
    records = [
        {
            "id": i,
            "em": i % 2,
            "f1": 0.5,
            "cite_correct": 1,
            "cite_total": 2,
            "gold_found": 1,
            "gold_total": 2,
            "seconds": 1.0,
            "steps": [{"reference_cost_usd": 0.01}],
        }
        for i in range(20)
    ]
    value, low, high = bootstrap(
        records, lambda rs: sum(r["em"] for r in rs) / len(rs), samples=500
    )
    assert value == 0.5 and low < 0.5 < high
    ci = intervals(records, samples=100)
    assert ci["citation_precision"] == [0.5, 0.5, 0.5]
    assert ci["reference_cost_usd_per_question"][0] == 0.01
    better = [{**r, "em": 1} for r in records]
    diff = differences(better, records, samples=300)["exact_match"]
    assert diff[0] == 0.5 and diff[1] > 0  # the whole interval is above zero
    assert paired_difference(records, [], lambda rs: 0.0) == (0.0, 0.0, 0.0)
