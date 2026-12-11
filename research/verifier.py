"""Two-stage claim verifier.

Stage 1, deterministic and free: every number in the claim must occur in the text
of the cited sources, and at least half of the claim's names (capitalised words)
must occur there too. A claim that fails is rejected without an LLM call.

Stage 2, the model: it must copy the evidence sentence that matters (``quote``),
say whether that sentence is about the claim's subject and classify the relation
as ``supports``, ``contradicts`` or ``not_mentioned`` (a contradiction-oriented
prompt, JSON answer). The claim is supported only if the relation is
``supports``, the subject matches and the quote really occurs in the evidence.

The human-readable reason is built from these fields, never taken as free text
from the model, so it always agrees with the outcome: a supported claim's reason
starts with "Confermata"/"Supported" and quotes the source, any other starts with
"Non confermata"/"Not supported" and says why.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, Protocol

from research.llm import Completion, parse_json_object

Relation = Literal[
    "supports",
    "contradicts",
    "not_mentioned",
    "wrong_subject",
    "ungrounded_quote",
    "quote_mismatch",
    "missing_number",
    "missing_names",
    "no_source",
    "unparseable",
    "error",
]

VERIFIER_PROMPT = """ROLE: verifier
You are a strict fact checker looking for errors. Check one claim against the evidence.
The text is about: {subject}. A claim without an explicit subject refers to it.
1. "quote": copy word for word the evidence sentence most relevant to the claim \
("" if there is none).
2. "subject_ok": true if that sentence is about the same person, work or thing as \
the claim, false if it is about someone or something else.
3. "relation": "supports" only if the quote states the claim (paraphrase or \
translation is fine, but every name, number, date, place and role must match); \
"contradicts" if it states something incompatible (a different name, number, \
date, place or role); otherwise "not_mentioned".
Claim: {claim}
Evidence:
{evidence}
Reply only with JSON: {{"quote": "...", "subject_ok": true, "relation": "supports"}}"""

LEGACY_PROMPT = """ROLE: verifier
You are a strict fact checker. Decide whether the evidence explicitly states the \
claim. Paraphrases are fine; facts that are missing from the evidence or \
contradict it are not supported, and so are statements about what the sources \
do or do not mention.
Claim: {claim}
Evidence:
{evidence}
Reply only with JSON: {{"supported": true or false, "reason": "<one sentence>"}}"""

MIN_NAME_SHARE = 0.5
MIN_QUOTE_OVERLAP = 0.6

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[\w'’-]+", flags=re.UNICODE)  # noqa: RUF001 - apostrophes
COMMON_CAPITALISED = frozenset(
    """the a an in on at of and or but he she it they his her its their this that these
    those there when where after before during while with from for by as also both
    il lo la i gli le un una uno nel nella negli nelle del della dei degli delle dal
    dalla con per tra fra su sono è ha hanno era fu nato nata dopo prima durante
    january february march april may june july august september october november december
    gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre
    dicembre""".split()  # noqa: SIM905 - readable word list
)

TEMPLATES = {
    "it": {
        "supports": "Confermata: la fonte dice «{quote}».",
        "contradicts": "Non confermata: la fonte dice altro: «{quote}».",
        "not_mentioned": "Non confermata: le fonti citate non lo dicono.",
        "wrong_subject": "Non confermata: il passo «{quote}» riguarda un altro soggetto.",
        "ungrounded_quote": "Non confermata: il passo indicato non si trova nel testo della fonte.",
        "quote_mismatch": "Non confermata: il passo «{quote}» non contiene: {detail}.",
        "missing_number": "Non confermata: numeri assenti dalle fonti citate: {detail}.",
        "missing_names": "Non confermata: nomi assenti dalle fonti citate: {detail}.",
        "no_source": "Non confermata: la frase non cita nessuna fonte valida.",
        "unparseable": "Non confermata: risposta del verificatore non leggibile.",
        "error": "Non confermata: verifica non riuscita ({detail}).",
    },
    "en": {
        "supports": "Supported: the source says “{quote}”.",
        "contradicts": "Not supported: the source says something else: “{quote}”.",
        "not_mentioned": "Not supported: the cited sources do not say it.",
        "wrong_subject": "Not supported: the passage “{quote}” is about someone or something else.",
        "ungrounded_quote": "Not supported: the quoted passage is not in the source text.",
        "quote_mismatch": "Not supported: the passage “{quote}” does not contain: {detail}.",
        "missing_number": "Not supported: numbers absent from the cited sources: {detail}.",
        "missing_names": "Not supported: names absent from the cited sources: {detail}.",
        "no_source": "Not supported: the sentence cites no valid source.",
        "unparseable": "Not supported: the verifier's answer could not be read.",
        "error": "Not supported: the check failed ({detail}).",
    },
}


class Asker(Protocol):
    """Anything that can send a JSON prompt and count its usage (``agents.Meter``)."""

    def ask(self, prompt: str, max_tokens: int) -> Completion:
        """Return the model's answer."""
        ...


@dataclass(frozen=True)
class Check:
    """Outcome of verifying one claim."""

    supported: bool
    relation: Relation
    stage: str  # "anchors" (no LLM call) or "llm"
    quote: str
    reason: str


def fold(text: str) -> str:
    """Lower case without accents, for robust matching across sources."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def numbers(text: str) -> set[str]:
    """Numbers in ``text`` with thousands separators removed (``10,000`` -> ``10000``)."""
    found = set()
    for raw in _NUMBER.findall(text):
        compact = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", raw)
        found.add(compact)
    return found


def names(text: str) -> list[str]:
    """Capitalised words that look like names.

    Stopwords are skipped, and so is a sentence's first word unless the next word is
    capitalised too (``Marinella Senatore ...`` counts, ``Founded in ...`` does not).
    """
    words = list(_WORD.finditer(text))
    result: list[str] = []
    for i, match in enumerate(words):
        word = match.group(0)
        if not word[:1].isupper() or fold(word) in COMMON_CAPITALISED:
            continue
        before = text[: match.start()].rstrip()
        starts_sentence = not before or before[-1] in '.!?:;«“"('
        following = words[i + 1].group(0) if i + 1 < len(words) else ""
        if not starts_sentence or following[:1].isupper():
            result.append(word)
    return list(dict.fromkeys(result))


def _present(name: str, folded_text: str) -> bool:
    return re.search(rf"\b{re.escape(fold(name))}\b", folded_text) is not None


def anchor_check(claim: str, evidence: str, *, strict: bool = False) -> tuple[Relation, str] | None:
    """Stage 1: return a failing relation and its detail, or None if the claim passes.

    With ``strict`` (claim and source in the same language) every name must occur
    in the source; otherwise half of them is enough, since place names get
    translated (Monaco di Baviera / Munich).
    """
    have_numbers = numbers(evidence)
    missing = sorted(n for n in numbers(claim) if n not in have_numbers)
    if missing:
        return "missing_number", ", ".join(missing)
    claim_names = names(claim)
    if claim_names:
        folded = fold(evidence)
        found = [n for n in claim_names if _present(n, folded)]
        if len(found) < (1.0 if strict else MIN_NAME_SHARE) * len(claim_names):
            absent = [n for n in claim_names if n not in found]
            return "missing_names", ", ".join(absent)
    return None


def grounded(quote: str, evidence: str) -> bool:
    """Return True if most words of ``quote`` occur in ``evidence`` (models copy loosely)."""
    words = [fold(w) for w in _WORD.findall(quote)]
    if not words:
        return False
    pool = set(fold(w) for w in _WORD.findall(evidence))
    return sum(w in pool for w in words) / len(words) >= MIN_QUOTE_OVERLAP


def reason_for(
    relation: Relation, *, quote: str = "", detail: str = "", language: str = "en"
) -> str:
    """Human-readable reason that always agrees with the relation."""
    lang = "it" if language.lower().startswith("it") else "en"
    short = " ".join(quote.split())
    if len(short) > 220:
        short = short[:217] + "..."
    return TEMPLATES[lang][relation].format(quote=short, detail=detail)


def make_check(
    relation: Relation, stage: str, *, quote: str = "", detail: str = "", language: str = "en"
) -> Check:
    """Build a :class:`Check` whose reason is derived from ``relation``."""
    return Check(
        supported=relation == "supports",
        relation=relation,
        stage=stage,
        quote=quote,
        reason=reason_for(relation, quote=quote, detail=detail, language=language),
    )


def quote_mismatch(claim: str, quote: str, evidence: str, subject: str, *, strict: bool) -> str:
    """Return what the claim says that its supporting quote does not ("" if nothing).

    Numbers must occur in the quote. With ``strict``, a name that is missing from
    the quote but occurs elsewhere in the evidence is the mark of a swapped name
    (the model quoted the right sentence but missed the substitution). Names of
    the subject are exempt, since sentences often refer to it with a pronoun.
    """
    quoted = numbers(quote)
    missing = [n for n in sorted(numbers(claim)) if n not in quoted]
    if strict:
        folded_quote, folded_evidence, folded_subject = fold(quote), fold(evidence), fold(subject)
        for name in names(claim):
            if _present(name, folded_subject) or _present(name, folded_quote):
                continue
            if _present(name, folded_evidence):
                missing.append(name)
    return ", ".join(missing)


def llm_check(
    asker: Asker,
    claim: str,
    evidence: str,
    *,
    subject: str,
    language: str = "en",
    strict: bool = False,
) -> Check:
    """Stage 2: structured, contradiction-oriented judgement by the model."""
    prompt = VERIFIER_PROMPT.format(subject=subject, claim=claim, evidence=evidence)
    data = parse_json_object(asker.ask(prompt, 160).text)
    raw = data.get("relation") if data else None
    relations: dict[str, Relation] = {
        "supports": "supports",
        "contradicts": "contradicts",
        "not_mentioned": "not_mentioned",
    }
    if data is None or raw not in relations:
        return make_check("unparseable", "llm", language=language)
    relation = relations[str(raw)]
    quote = str(data.get("quote") or "").strip()
    if relation == "supports":
        if data.get("subject_ok") is False:
            return make_check("wrong_subject", "llm", quote=quote, language=language)
        if not grounded(quote, evidence):
            return make_check("ungrounded_quote", "llm", quote=quote, language=language)
        mismatch = quote_mismatch(claim, quote, evidence, subject, strict=strict)
        if mismatch:
            return make_check(
                "quote_mismatch", "llm", quote=quote, detail=mismatch, language=language
            )
    if relation == "contradicts" and not quote:
        relation = "not_mentioned"
    return make_check(relation, "llm", quote=quote, language=language)


def check_claim(
    asker: Asker,
    claim: str,
    *,
    evidence: str,
    full_text: str,
    subject: str,
    language: str = "en",
    strict: bool = False,
) -> Check:
    """Run both stages: anchors against ``full_text``, then the model on ``evidence``.

    ``strict`` means the claim and its sources are in the same language.
    """
    if not full_text.strip():
        return make_check("no_source", "anchors", language=language)
    failed = anchor_check(claim, full_text, strict=strict)
    if failed is not None:
        relation, detail = failed
        return make_check(relation, "anchors", detail=detail, language=language)
    return llm_check(asker, claim, evidence, subject=subject, language=language, strict=strict)


def legacy_check(asker: Asker, claim: str, evidence: str) -> Check:
    """Run the first verifier (one free-form LLM judgement), kept as the baseline."""
    data = parse_json_object(
        asker.ask(LEGACY_PROMPT.format(claim=claim, evidence=evidence), 96).text
    )
    if data is None or not isinstance(data.get("supported"), bool):
        return Check(False, "unparseable", "llm", "", "unparseable")
    supported = bool(data["supported"])
    return Check(
        supported, "supports" if supported else "not_mentioned", "llm", "", str(data.get("reason"))
    )
