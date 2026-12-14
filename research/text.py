"""Text utilities: passages, lexical ranking and the HotpotQA answer metrics."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from research.state import Source

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "which",
        "who",
        "whom",
        "whose",
        "what",
        "when",
        "where",
        "why",
        "how",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "as",
        "did",
        "does",
        "do",
        "has",
        "have",
        "had",
        "not",
        "no",
        "yes",
        "than",
        "then",
        "there",
        "their",
        "they",
        "he",
        "she",
        "his",
        "her",
        "di",
        "il",
        "lo",
        "la",
        "i",
        "gli",
        "le",
        "un",
        "una",
        "del",
        "della",
        "dei",
        "delle",
        "che",
        "e",
        "è",
        "per",
        "con",
        "su",
        "da",
        "in",
        "nel",
    ]
)
_WORD = re.compile(r"\w+", flags=re.UNICODE)


@dataclass(frozen=True)
class Passage:
    """A chunk of a source, labelled ``S3 §2``."""

    source_id: str
    index: int
    text: str

    @property
    def label(self) -> str:
        """Citation label shown to the model."""
        return f"{self.source_id} §{self.index}"


def terms(text: str) -> list[str]:
    """Lower-cased content words of ``text``."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def passages(source: Source, words: int = 120) -> list[Passage]:
    """Split a source into passages of about ``words`` words, keeping paragraph starts."""
    chunks: list[str] = []
    current: list[str] = []
    for paragraph in source["text"].split("\n"):
        tokens = paragraph.split()
        if paragraph.strip().startswith("=="):  # Wikipedia section heading
            continue
        for token in tokens:
            current.append(token)
            if len(current) >= words:
                chunks.append(" ".join(current))
                current = []
    if current:
        chunks.append(" ".join(current))
    title = source["title"]
    return [Passage(source["id"], i, f"({title}) {c}") for i, c in enumerate(chunks)]


def rank(query: str, candidates: Iterable[Passage], top: int) -> list[Passage]:
    """Return the ``top`` passages by BM25-style term overlap with ``query``.

    The first passage of each source (the article lead) gets a small bonus, since
    for encyclopedic sources it usually holds the defining facts.
    """
    pool = list(candidates)
    if not pool:
        return []
    docs = [Counter(terms(p.text)) for p in pool]
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(doc.keys())
    avg = sum(sum(d.values()) for d in docs) / len(docs) or 1.0
    q_terms = set(terms(query))
    scored = []
    for passage, doc in zip(pool, docs, strict=True):
        length = sum(doc.values()) or 1
        score = 0.0
        for term in q_terms & doc.keys():
            idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
            tf = doc[term]
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg))
        if passage.index == 0:
            score += 0.5
        scored.append((score, passage))
    scored.sort(key=lambda item: -item[0])
    return [p for _, p in scored[:top]]


# --- HotpotQA official answer normalisation and metrics --------------------------


def normalize_answer(text: str) -> str:
    """Lower case, drop punctuation and articles, collapse whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> bool:
    """HotpotQA exact match after normalisation."""
    return normalize_answer(prediction) == normalize_answer(gold)


def f1_score(prediction: str, gold: str) -> float:
    """HotpotQA token F1 (yes/no/noanswer must match exactly)."""
    pred, ref = normalize_answer(prediction), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (pred in special or ref in special) and pred != ref:
        return 0.0
    pred_tokens, ref_tokens = pred.split(), ref.split()
    common = Counter(pred_tokens) & Counter(ref_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)
