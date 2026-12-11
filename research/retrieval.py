"""Passage retrieval: lexical (BM25-style) alone, or fused with nomic-embed-text embeddings.

``HybridRetriever`` ranks passages twice, by term overlap and by cosine similarity
of Ollama embeddings (``nomic-embed-text``, with its ``search_query:`` /
``search_document:`` prefixes), and merges the two orders by reciprocal rank
fusion. Embeddings are cached on disk (``data/cache/embeddings``, git-ignored).
If the embedding call fails, ranking falls back to the lexical order.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from pipeline.llm import DEFAULT_OLLAMA_URL
from research.text import Passage, rank

EMBED_MODEL = "nomic-embed-text"
DEFAULT_EMBED_CACHE = Path("data/cache/embeddings")
RRF_K = 60


class Retriever(Protocol):
    """Picks the passages most relevant to a query."""

    def rank(self, query: str, candidates: Iterable[Passage], top: int) -> list[Passage]:
        """Return the ``top`` passages for ``query``."""
        ...


class LexicalRetriever:
    """BM25-style term overlap (no model needed)."""

    name = "lexical"

    def rank(self, query: str, candidates: Iterable[Passage], top: int) -> list[Passage]:
        """Return the ``top`` passages by term overlap."""
        return rank(query, candidates, top)


class EmbeddingError(RuntimeError):
    """The embedding backend failed."""


class OllamaEmbedder:
    """``/api/embed`` client with a disk cache keyed by model and text."""

    def __init__(
        self,
        model: str = EMBED_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        cache_dir: str | Path | None = DEFAULT_EMBED_CACHE,
        timeout: float = 120.0,
        batch: int = 32,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.batch = batch
        self.cache_path = (
            Path(cache_dir) / f"{model.replace(':', '_')}.jsonl" if cache_dir else None
        )
        self.calls = 0
        self._cache: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._loaded = False

    def is_available(self) -> bool:
        """Return True if the server answers and the embedding model is installed."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=3) as resp:
                tags = json.load(resp)
        except (urllib.error.URLError, OSError, ValueError):
            return False
        installed = {m.get("name") for m in tags.get("models", [])}
        return self.model in installed or f"{self.model}:latest" in installed

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.cache_path is None or not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                self._cache[entry["k"]] = entry["v"]
            except (ValueError, KeyError, TypeError):
                continue

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` (already prefixed), from cache when possible."""
        with self._lock:
            self._load()
            missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self._cache]
        for start in range(0, len(missing), self.batch):
            chunk = missing[start : start + self.batch]
            vectors = self._request(chunk)
            with self._lock:
                lines = []
                for text, vector in zip(chunk, vectors, strict=True):
                    self._cache[self._key(text)] = vector
                    lines.append(
                        json.dumps({"k": self._key(text), "v": [round(x, 6) for x in vector]})
                    )
                if self.cache_path is not None:
                    self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.cache_path.open("a", encoding="utf-8") as stream:
                        stream.write("\n".join(lines) + "\n")
        with self._lock:
            return [self._cache[self._key(t)] for t in texts]

    def _request(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts, "keep_alive": "10m"}).encode()
        request = urllib.request.Request(
            f"{self.base_url}/api/embed", data=body, headers={"Content-Type": "application/json"}
        )
        self.calls += 1
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.load(resp)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise EmbeddingError(f"embedding request failed: {exc}") from exc
        vectors = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise EmbeddingError("embedding response has the wrong shape")
        return [[float(x) for x in v] for v in vectors]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity (0 for a zero vector)."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class Embedder(Protocol):
    """Turns texts into vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text."""
        ...


class HybridRetriever:
    """Reciprocal rank fusion of the lexical order and the embedding order."""

    name = "hybrid"

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.failures = 0

    def rank(self, query: str, candidates: Iterable[Passage], top: int) -> list[Passage]:
        """Return the ``top`` passages by fused rank; lexical order if embedding fails."""
        pool = list(candidates)
        if not pool:
            return []
        lexical = rank(query, pool, len(pool))
        try:
            vectors = self.embedder.embed(
                [f"search_query: {query}"] + [f"search_document: {p.text}" for p in pool]
            )
        except EmbeddingError:
            self.failures += 1
            return lexical[:top]
        query_vec, doc_vecs = vectors[0], vectors[1:]
        by_vector = sorted(range(len(pool)), key=lambda i: -cosine(query_vec, doc_vecs[i]))
        position = {id(p): r for r, p in enumerate(lexical)}
        scores = [1 / (RRF_K + position[id(p)]) for p in pool]
        for r, i in enumerate(by_vector):
            scores[i] += 1 / (RRF_K + r)
        order = sorted(range(len(pool)), key=lambda i: -scores[i])
        return [pool[i] for i in order[:top]]


def make_retriever(kind: str = "hybrid", embedder: OllamaEmbedder | None = None) -> Retriever:
    """``"hybrid"`` (lexical + nomic-embed-text) when the model is installed, else lexical."""
    if kind not in ("hybrid", "lexical"):
        raise ValueError(f"retrieval must be 'hybrid' or 'lexical', got {kind!r}")
    if kind == "lexical":
        return LexicalRetriever()
    backend = embedder or OllamaEmbedder()
    if not backend.is_available():
        return LexicalRetriever()
    return HybridRetriever(backend)
