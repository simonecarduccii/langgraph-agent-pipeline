"""Offline fakes for the research graph: a scripted model and an in-memory toolbox."""

from __future__ import annotations

import json

from research.http import FetchError
from research.llm import ScriptedLLM
from research.state import Source

DOCS = {
    "alpha": Source(
        id="",
        title="Alpha (band)",
        url="https://example.org/alpha",
        origin="wikipedia",
        text="Alpha is a rock band formed by Beta Records in 2001.\n== History ==\n"
        "The band toured Europe in 2005.",
    ),
    "beta": Source(
        id="",
        title="Beta Records",
        url="https://example.org/beta",
        origin="wikipedia",
        text="Beta Records is a record label founded by Gamma Rossi in 1990 in Milan.",
    ),
}


class FakeTools:
    """Returns canned sources; ``fail`` queries raise like a network error."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.read_urls: list[str] = []

    def search(self, query: str, limit: int) -> list[Source]:
        self.queries.append(query)
        if "fail" in query.lower():
            raise FetchError("network down")
        return [dict(doc) for key, doc in DOCS.items() if key in query.lower()][:limit]  # type: ignore[misc]

    def read(self, url: str) -> Source:
        self.read_urls.append(url)
        if "blocked" in url:
            raise FetchError("robots.txt disallows it")
        return Source(id="", title="Seed page", url=url, origin="web", text="Alpha plays jazz too.")


def researcher(prompt: str) -> str:
    if "Still needed" in prompt:
        return json.dumps({"queries": ["Beta Records"]})
    return json.dumps({"queries": ["Alpha", "fail query"]})


def analyst(prompt: str) -> str:
    facts = [{"fact": "Alpha was formed by Beta Records.", "sources": ["S1 §0"]}]
    if "[S2" in prompt:
        facts.append({"fact": "Beta Records was founded by Gamma Rossi.", "sources": ["[S2]"]})
        return json.dumps({"facts": facts, "missing": ""})
    return json.dumps({"facts": facts, "missing": "Beta Records"})


def writer(prompt: str) -> str:
    sentences = [
        {"text": "Alpha was formed by Beta Records.", "sources": ["S1"]},
        {"text": "Beta Records was founded by Gamma Rossi.", "sources": ["S2"]},
    ]
    if "fact checker rejected" not in prompt:
        sentences.append({"text": "Alpha won a Grammy.", "sources": ["S1"]})
    return json.dumps({"answer": "Gamma Rossi", "sentences": sentences})


def verifier(prompt: str) -> str:
    claim = prompt.split("Claim:")[1].split("\n", maxsplit=1)[0].strip()
    if "Grammy" in claim:
        return json.dumps(
            {
                "quote": "The band toured Europe in 2005.",
                "subject_ok": True,
                "relation": "contradicts",
            }
        )
    return json.dumps({"quote": claim, "subject_ok": True, "relation": "supports"})


def scripted(**overrides: object) -> ScriptedLLM:
    responders = {
        "ROLE: researcher": researcher,
        "ROLE: analyst": analyst,
        "ROLE: writer": writer,
        "ROLE: verifier": verifier,
    }
    responders.update(overrides)  # type: ignore[arg-type]
    return ScriptedLLM(responders)  # type: ignore[arg-type]
