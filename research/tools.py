"""Research tools over open public sources.

* Wikipedia (any language edition): full-text search and plain-text article extracts
  through the MediaWiki Action API.
* Wikidata: entity search (label, description, aliases).
* arXiv: paper search through the public Atom API (title, authors, abstract).
* ``read_page``: any web page, only if its robots.txt allows it; HTML is reduced to text.

Every tool returns :class:`~research.state.Source`-shaped dicts with a stable URL,
so the writer can cite them and the verifier can check claims against them.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any, Protocol

from research.http import FetchError, PoliteFetcher
from research.state import Source

MAX_SOURCE_CHARS = 20_000
ATOM = "{http://www.w3.org/2005/Atom}"


class Tools(Protocol):
    """What the researcher needs: search, then read results as sources."""

    def search(self, query: str, limit: int) -> list[Source]:
        """Return up to ``limit`` sources for ``query`` (text included)."""
        ...


def _json(fetcher: PoliteFetcher, url: str) -> dict[str, Any]:
    try:
        data = json.loads(fetcher.get(url, kind="api"))
    except ValueError as exc:
        raise FetchError(f"not JSON: {url}") from exc
    if not isinstance(data, dict):
        raise FetchError(f"unexpected JSON payload from {url}")
    return data


def _source(title: str, url: str, origin: str, text: str) -> Source:
    return Source(id="", title=title, url=url, origin=origin, text=text[:MAX_SOURCE_CHARS])


class Wikipedia:
    """Wikipedia search + article extracts for one language edition."""

    def __init__(self, fetcher: PoliteFetcher, lang: str = "en") -> None:
        if not re.fullmatch(r"[a-z\-]{2,12}", lang):
            raise ValueError(f"invalid Wikipedia language code: {lang!r}")
        self.fetcher = fetcher
        self.lang = lang
        self.api = f"https://{lang}.wikipedia.org/w/api.php"

    def search_titles(self, query: str, limit: int = 3) -> list[str]:
        """Return the titles of the top ``limit`` articles for ``query``."""
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(limit),
            "srprop": "",
            "format": "json",
            "formatversion": "2",
        }
        data = _json(self.fetcher, f"{self.api}?{urllib.parse.urlencode(params)}")
        hits = data.get("query", {}).get("search", [])
        return [str(hit["title"]) for hit in hits if isinstance(hit, dict) and "title" in hit]

    def article(self, title: str) -> Source | None:
        """Return the plain-text article ``title`` (redirects followed), or None if missing."""
        params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "redirects": "1",
            "titles": title,
            "format": "json",
            "formatversion": "2",
        }
        data = _json(self.fetcher, f"{self.api}?{urllib.parse.urlencode(params)}")
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or not pages[0].get("extract"):
            return None
        page = pages[0]
        real = str(page["title"])
        url = f"https://{self.lang}.wikipedia.org/wiki/{urllib.parse.quote(real.replace(' ', '_'))}"
        return _source(real, url, "wikipedia", str(page["extract"]))

    def search(self, query: str, limit: int) -> list[Source]:
        """Search, then fetch each hit as a source."""
        found = (self.article(title) for title in self.search_titles(query, limit))
        return [source for source in found if source is not None]


class Wikidata:
    """Wikidata entity search: short structured descriptions of entities."""

    API = "https://www.wikidata.org/w/api.php"

    def __init__(self, fetcher: PoliteFetcher, lang: str = "en") -> None:
        self.fetcher = fetcher
        self.lang = lang

    def search(self, query: str, limit: int) -> list[Source]:
        """Return one source per matching entity: label, description and aliases."""
        params = {
            "action": "wbsearchentities",
            "search": query,
            "language": self.lang,
            "uselang": self.lang,
            "limit": str(limit),
            "format": "json",
        }
        data = _json(self.fetcher, f"{self.API}?{urllib.parse.urlencode(params)}")
        sources = []
        for hit in data.get("search", []):
            label, description = hit.get("label", hit.get("id", "")), hit.get("description", "")
            aliases = ", ".join(hit.get("aliases", []))
            text = f"{label}: {description}." + (f" Also known as: {aliases}." if aliases else "")
            url = f"https://www.wikidata.org/wiki/{hit.get('id', '')}"
            sources.append(_source(f"{label} (Wikidata)", url, "wikidata", text))
        return sources


class Arxiv:
    """arXiv paper search (title, authors, abstract); 3 s between requests."""

    API = "https://export.arxiv.org/api/query"

    def __init__(self, fetcher: PoliteFetcher) -> None:
        self.fetcher = fetcher

    def search(self, query: str, limit: int) -> list[Source]:
        """Return one source per paper: its abstract page URL and text."""
        params = {"search_query": f"all:{query}", "start": "0", "max_results": str(limit)}
        body = self.fetcher.get(f"{self.API}?{urllib.parse.urlencode(params)}", kind="api")
        try:
            root = ET.fromstring(body)
        except ET.ParseError as exc:
            raise FetchError(f"arXiv sent invalid XML: {exc}") from exc
        sources = []
        for entry in root.iter(f"{ATOM}entry"):
            title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
            abstract = " ".join((entry.findtext(f"{ATOM}summary") or "").split())
            url = (entry.findtext(f"{ATOM}id") or "").strip()
            authors = ", ".join(
                (a.findtext(f"{ATOM}name") or "").strip() for a in entry.iter(f"{ATOM}author")
            )
            if title and url:
                text = f"{title}. Authors: {authors}. Abstract: {abstract}"
                sources.append(_source(title, url, "arxiv", text))
        return sources


class _TextExtractor(HTMLParser):
    SKIP = frozenset({"script", "style", "noscript", "nav", "footer", "header", "svg"})
    BLOCK = frozenset({"p", "div", "li", "br", "h1", "h2", "h3", "h4", "tr", "section"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(markup: str) -> tuple[str, str]:
    """Return ``(title, text)`` of an HTML document, scripts and navigation removed."""
    parser = _TextExtractor()
    parser.feed(markup)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return html.unescape(parser.title.strip()), "\n".join(line for line in lines if line)


def read_page(fetcher: PoliteFetcher, url: str) -> Source:
    """Fetch a web page (robots.txt enforced) and return it as a source."""
    if urllib.parse.urlsplit(url).scheme not in {"http", "https"}:
        raise FetchError(f"only http(s) URLs can be read: {url}")
    title, text = html_to_text(fetcher.get(url, kind="page"))
    return _source(title or url, url, "web", text)


class Toolbox:
    """The researcher's tools: search across the enabled backends, plus page reading."""

    def __init__(
        self,
        fetcher: PoliteFetcher,
        backends: tuple[str, ...] = ("wikipedia",),
        wiki_lang: str = "en",
    ) -> None:
        """``wiki_lang`` may list several editions, e.g. ``"it,en"`` (searched in that order)."""
        unknown = set(backends) - {"wikipedia", "wikidata", "arxiv"}
        if unknown or not backends:
            raise ValueError(f"unknown or empty backends: {sorted(unknown) or backends}")
        self.fetcher = fetcher
        self.backends: dict[str, Tools] = {}
        langs = [lang.strip() for lang in wiki_lang.split(",") if lang.strip()] or ["en"]
        for name in backends:
            if name == "wikipedia":
                for lang in langs:
                    self.backends[f"wikipedia-{lang}"] = Wikipedia(fetcher, lang)
            elif name == "wikidata":
                self.backends[name] = Wikidata(fetcher, langs[0])
            else:
                self.backends[name] = Arxiv(fetcher)

    def search(self, query: str, limit: int) -> list[Source]:
        """Query every backend; a failing backend is skipped, not fatal."""
        results: list[Source] = []
        errors = []
        for name, backend in self.backends.items():
            try:
                results.extend(backend.search(query, limit))
            except FetchError as exc:
                errors.append(f"{name}: {exc}")
        if errors and not results:
            raise FetchError("; ".join(errors))
        return results

    def read(self, url: str) -> Source:
        """Read one web page as a source (robots.txt enforced)."""
        return read_page(self.fetcher, url)
