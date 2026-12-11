"""Bohème use case: an Italian article draft with numbered sources and a verification sheet.

The topic is an artist or a theme, given directly or taken from a boheme-scout
review queue (``review_queue.json``, schema 1.0: ``items[].name``, ``sources``,
``details.website``). The draft is written in Italian from it.wikipedia first and
en.wikipedia second (plus Wikidata), then every sentence is checked by the verifier.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from datetime import date
from pathlib import Path
from typing import Any

QUESTION_TEMPLATE = (
    "Chi è {topic}? Raccogli i fatti per un articolo di Bohème, rivista di cultura e arte: "
    "formazione, opere e progetti principali, mostre, premi e temi del lavoro."
)
ROLE_LABELS = {"sentence": "frase", "headline": "titolo", "subtitle": "sottotitolo"}
ORIGINS = {
    "wikipedia.org": "Wikipedia",
    "wikidata.org": "Wikidata",
    "arxiv.org": "arXiv",
}


def load_candidate(queue_path: str | Path, pick: str = "1") -> dict[str, Any]:
    """Return one item of a boheme-scout review queue, by position (1-based) or by name."""
    data = json.loads(Path(queue_path).read_text(encoding="utf-8"))
    items = data.get("items", []) if isinstance(data, dict) else []
    if not items:
        raise ValueError(f"{queue_path} has no items")
    if pick.isdigit():
        index = int(pick) - 1
        if not 0 <= index < len(items):
            raise ValueError(f"--pick {pick}: the queue has {len(items)} items")
        item = items[index]
    else:
        matches = [i for i in items if pick.lower() in str(i.get("name", "")).lower()]
        if not matches:
            raise ValueError(f"no item named {pick!r} in {queue_path}")
        item = matches[0]
    if not str(item.get("name", "")).strip():
        raise ValueError("queue item has no name")
    return dict(item)


def candidate_urls(item: dict[str, Any]) -> list[str]:
    """Pages worth reading for a queue item: its website (robots.txt is checked later)."""
    website = (item.get("details") or {}).get("website")
    return [website] if isinstance(website, str) and website.startswith("http") else []


def question_for(topic: str) -> str:
    """Return the research question the graph works on."""
    return QUESTION_TEMPLATE.format(topic=topic.strip())


def slug(text: str) -> str:
    """File-name friendly version of ``text``."""
    value = re.sub(r"[^\w]+", "-", text.lower(), flags=re.UNICODE).strip("-")
    return value[:60] or "articolo"


def origin_label(url: str) -> str:
    """Human label of a source URL, e.g. ``Wikipedia (it)``."""
    host = urllib.parse.urlsplit(url).netloc
    for domain, label in ORIGINS.items():
        if host.endswith(domain):
            lang = host.split(".")[0]
            return f"{label} ({lang})" if label == "Wikipedia" else label
    return host or "web"


def render_markdown(
    topic: str, final: dict[str, Any], *, model: str, candidate: dict[str, Any] | None = None
) -> str:
    """Render the draft as Markdown: [n] citations, numbered sources, verification sheet."""
    refs = {r["id"]: r for r in final.get("all_references", final.get("references", []))}
    checks = final.get("checks") or []
    numbers: dict[str, int] = {}
    for check in sorted(checks, key=lambda c: not c["supported"]):  # confirmed ones first
        for sid in check["sources"]:
            if sid in refs:
                numbers.setdefault(sid, len(numbers) + 1)

    def cite(sources: list[str]) -> str:
        return "".join(f"[{numbers[s]}]" for s in sources if s in numbers) or "[senza fonte]"

    kept = [c for c in checks if c["supported"] and c.get("role", "sentence") == "sentence"]
    confirmed = sum(1 for c in checks if c["supported"])
    lines = [f"# {final.get('answer') or topic}", ""]
    if final.get("subtitle"):
        lines += [f"**{final['subtitle']}**", ""]
    lines += [
        f"*Bozza per Bohème. Ricerca: {topic}. Generata il {date.today().isoformat()} "
        f"con {model}. Parti confermate dal verificatore (titolo, sottotitolo e frasi): "
        f"{confirmed} su {len(checks)}.*",
        "",
    ]
    if candidate:
        reasons = "; ".join(candidate.get("reasons_it") or [])
        lines += [f"> Candidatura dalla coda di boheme-scout: {candidate['name']}. {reasons}", ""]
    body = " ".join(f"{c['text']} {cite(c['sources'])}" for c in kept)
    lines += [body or "(nessuna frase ha superato la verifica: serve altra ricerca)", ""]
    lines += ["## Fonti", ""]
    for sid, number in sorted(numbers.items(), key=lambda item: item[1]):
        ref = refs.get(sid, {"title": sid, "url": ""})
        lines.append(f"{number}. [{ref['title']}]({ref['url']}), {origin_label(ref['url'])}")
    if not numbers:
        lines.append("(nessuna)")
    lines += [
        "",
        "## Scheda delle verifiche",
        "",
        "Titolo, sottotitolo e ogni frase sono stati confrontati con il testo delle fonti: prima "
        "un controllo automatico (numeri e nomi devono comparire nella fonte), poi il modello, "
        "che deve citare il passo della fonte. Un titolo non confermato è sostituito dal tema.",
        "",
        "| # | Parte | Testo | Fonti | Esito | Motivazione del verificatore |",
        "|---|---|---|---|---|---|",
    ]
    for i, check in enumerate(checks, start=1):
        outcome = "confermata" if check["supported"] else "**tolta**"
        source_ids = cite(check["sources"])
        text = check["text"].replace("|", "/")
        reason = str(check["reason"]).replace("|", "/")
        part = ROLE_LABELS.get(check.get("role", "sentence"), "frase")
        lines.append(f"| {i} | {part} | {text} | {source_ids} | {outcome} | {reason} |")
    lines += [
        "",
        "## Prima di pubblicare",
        "",
        "- La bozza è un punto di partenza: apri le fonti e controlla nomi, date e titoli.",
        "- Le frasi tolte non sono necessariamente false: la fonte citata non le conferma.",
    ]
    return "\n".join(lines) + "\n"
