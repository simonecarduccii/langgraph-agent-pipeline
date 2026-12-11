"""Polite fetcher, open-data tools, text utilities and the Ollama usage client."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from research.http import FetchError, PoliteFetcher, RobotsDisallowed
from research.llm import OllamaChat, ScriptedLLM, parse_json_object, reference_cost
from research.state import Source
from research.text import exact_match, f1_score, normalize_answer, passages, rank
from research.tools import Arxiv, Toolbox, Wikidata, Wikipedia, html_to_text, read_page


@pytest.fixture
def site():
    """Tiny web server: robots.txt, pages, a flaky URL and request counting."""
    state = {"hits": [], "robots": "User-agent: *\nDisallow: /private\n", "flaky": 1}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            state["hits"].append(self.path)
            if self.path == "/robots.txt":
                if state["robots"] is None:
                    return self._send(404, "")
                if state["robots"] == 503:
                    return self._send(503, "")
                return self._send(200, state["robots"])
            if self.path == "/flaky" and state["flaky"] > 0:
                state["flaky"] -= 1
                return self._send(503, "busy")
            if self.path == "/missing":
                return self._send(404, "")
            page = "<html><head><title>Hello &amp; welcome</title><script>x()</script></head>"
            return self._send(200, page + "<body><nav>menu</nav><p>Para  one.</p><p>Two</p></body>")

        def _send(self, status, body):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state["url"] = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state
    server.shutdown()
    server.server_close()


def fetcher(tmp_path, **kw):
    kw.setdefault("default_interval", 0.0)
    kw.setdefault("cache_dir", tmp_path / "cache")
    return PoliteFetcher(**kw)


def test_robots_txt_is_obeyed_and_cached(site, tmp_path):
    f = fetcher(tmp_path)
    page = read_page(f, f"{site['url']}/article")
    assert page["title"] == "Hello & welcome" and page["text"] == "Para one.\nTwo"
    with pytest.raises(RobotsDisallowed):
        f.get(f"{site['url']}/private/x")
    assert "/private/x" not in site["hits"]
    assert site["hits"].count("/robots.txt") == 1
    f.get(f"{site['url']}/article")  # disk cache: no new request
    assert site["hits"].count("/article") == 1
    assert fetcher(tmp_path, offline=True).get(f"{site['url']}/article").startswith("<html>")
    with pytest.raises(FetchError, match="offline"):
        fetcher(tmp_path, offline=True).get(f"{site['url']}/other")
    # APIs skip robots.txt but keep cache and rate limit
    assert f.get(f"{site['url']}/private/api", kind="api")
    with pytest.raises(FetchError, match="only http"):
        read_page(f, "file:///etc/passwd")


def test_missing_robots_allows_and_unreachable_robots_blocks(site, tmp_path):
    site["robots"] = None
    assert fetcher(tmp_path).allowed(f"{site['url']}/private/x")
    site["robots"] = 503
    assert not fetcher(tmp_path, retries=0).allowed(f"{site['url']}/page")


def test_retry_then_success_and_permanent_errors(site, tmp_path):
    f = fetcher(tmp_path, retries=2, default_interval=0.01)
    assert f.get(f"{site['url']}/flaky", kind="api").startswith("<html>")
    assert site["hits"].count("/flaky") == 2
    with pytest.raises(FetchError, match="404"):
        f.get(f"{site['url']}/missing", kind="api")
    assert site["hits"].count("/missing") == 1  # 404 is not retried
    with pytest.raises(FetchError):
        fetcher(tmp_path, retries=0, cache_dir=None).get("http://127.0.0.1:9/x", kind="api")


def test_rate_limit_spaces_requests_per_host(site, tmp_path):
    f = PoliteFetcher(cache_dir=None, default_interval=0.15)
    start = time.monotonic()
    for i in range(3):
        f.get(f"{site['url']}/p{i}", kind="api")
    assert time.monotonic() - start >= 0.3
    assert f.requests == 3


def test_corrupt_cache_entry_is_ignored(site, tmp_path):
    f = fetcher(tmp_path)
    url = f"{site['url']}/article"
    f.get(url, kind="api")
    path = f._cache_path(url)
    path.write_text("not json")
    assert f.get(url, kind="api").startswith("<html>")


class CannedFetcher:
    """Answers by URL substring, like the real APIs would."""

    def __init__(self, answers):
        self.answers, self.urls = answers, []

    def get(self, url, kind="page"):
        self.urls.append((url, kind))
        for key, body in self.answers.items():
            if key in url:
                if isinstance(body, Exception):
                    raise body
                return body if isinstance(body, str) else json.dumps(body)
        raise FetchError(f"no answer for {url}")


def test_wikipedia_search_and_article():
    f = CannedFetcher(
        {
            "list=search": {
                "query": {"search": [{"title": "Teatro alla Scala"}, {"title": "Gone"}]}
            },
            "titles=Teatro": {
                "query": {"pages": [{"title": "Teatro alla Scala", "extract": "An opera house."}]}
            },
            "titles=Gone": {"query": {"pages": [{"title": "Gone", "missing": True}]}},
        }
    )
    sources = Wikipedia(f, "it").search("Scala", 2)
    assert [s["title"] for s in sources] == ["Teatro alla Scala"]
    assert sources[0]["url"] == "https://it.wikipedia.org/wiki/Teatro_alla_Scala"
    assert all(kind == "api" for _, kind in f.urls)
    with pytest.raises(ValueError):
        Wikipedia(f, "../x")
    with pytest.raises(FetchError, match="not JSON"):
        Wikipedia(CannedFetcher({"api.php": "<html>"}), "en").search_titles("x")
    with pytest.raises(FetchError, match="unexpected"):
        Wikipedia(CannedFetcher({"api.php": "[1]"}), "en").search_titles("x")


def test_wikidata_and_arxiv():
    wd = CannedFetcher(
        {
            "wbsearchentities": {
                "search": [
                    {
                        "id": "Q1",
                        "label": "Verdi",
                        "description": "composer",
                        "aliases": ["G. Verdi"],
                    }
                ]
            }
        }
    )
    [entity] = Wikidata(wd).search("Verdi", 1)
    assert entity["text"] == "Verdi: composer. Also known as: G. Verdi."
    assert entity["url"] == "https://www.wikidata.org/wiki/Q1"
    atom = (
        '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1</id>'
        "<title>Opera  and AI</title><summary>We study\nopera.</summary>"
        "<author><name>A. B.</name></author></entry></feed>"
    )
    [paper] = Arxiv(CannedFetcher({"arxiv": atom})).search("opera", 1)
    assert paper["text"] == "Opera and AI. Authors: A. B.. Abstract: We study opera."
    with pytest.raises(FetchError, match="invalid XML"):
        Arxiv(CannedFetcher({"arxiv": "<feed"})).search("x", 1)


def test_toolbox_combines_backends_and_tolerates_partial_failure():
    f = CannedFetcher(
        {
            "list=search": {"query": {"search": [{"title": "A"}]}},
            "titles=A": {"query": {"pages": [{"title": "A", "extract": "text"}]}},
            "wikidata": FetchError("down"),
        }
    )
    box = Toolbox(f, ("wikipedia", "wikidata", "arxiv"), "en")
    assert [s["title"] for s in box.search("A", 1)] == ["A"]  # arxiv + wikidata failed
    with pytest.raises(FetchError):
        Toolbox(CannedFetcher({}), ("wikidata",)).search("A", 1)
    with pytest.raises(ValueError):
        Toolbox(f, ("google",))
    with pytest.raises(ValueError):
        Toolbox(f, ())


def test_html_to_text_skips_scripts_and_navigation():
    title, text = html_to_text(
        "<title>T</title><style>p{}</style><div>a<br>b</div><footer>f</footer>"
    )
    assert (title, text) == ("T", "a\nb")


def test_passages_and_ranking():
    src = Source(
        id="S1",
        title="Verdi",
        url="u",
        origin="wikipedia",
        text="Giuseppe Verdi was a composer.\n== Life ==\n"
        + "word " * 130
        + "\nAida premiered in Cairo.",
    )
    chunks = passages(src, words=120)
    assert chunks[0].label == "S1 §0" and chunks[0].text.startswith("(Verdi) Giuseppe")
    assert all("== Life ==" not in c.text for c in chunks)
    assert rank("Where did Aida premiere?", chunks, 1)[0].index == len(chunks) - 1
    assert rank("x", [], 3) == []


@pytest.mark.parametrize(
    ("pred", "gold", "em", "f1"),
    [
        ("The Bull Terrier", "Bull Terrier", True, 1.0),
        ("yes", "no", False, 0.0),
        ("March 2030", "March 30, 2025", False, 0.4),
        ("", "Eureka", False, 0.0),
    ],
)
def test_hotpotqa_metrics(pred, gold, em, f1):
    assert exact_match(pred, gold) is em
    assert f1_score(pred, gold) == pytest.approx(f1)
    assert normalize_answer("An  Apple!") == "apple"


def test_ollama_chat_reports_usage(fake_ollama):
    llm = OllamaChat("qwen3:8b", fake_ollama.url, seed=3, num_ctx=4096)
    fake_ollama.raw_body = json.dumps(
        {"response": "<think>x</think>{}", "prompt_eval_count": 120, "eval_count": 7}
    ).encode()
    out = llm.generate("hi", max_tokens=50, json_mode=True)
    assert (out.text, out.prompt_tokens, out.completion_tokens) == ("{}", 120, 7)
    body = fake_ollama.requests[0]
    assert body["format"] == "json" and body["think"] is False
    assert body["options"] == {"temperature": 0, "seed": 3, "num_predict": 50, "num_ctx": 4096}
    fake_ollama.raw_body = None
    fake_ollama.answer = "plain answer"
    out = llm.generate("a longer prompt here", max_tokens=5)
    assert out.prompt_tokens == 5 and out.completion_tokens == 3  # estimated: no usage fields
    assert "format" not in fake_ollama.requests[1]


def test_reference_cost_and_json_parsing():
    assert reference_cost(1_000_000, 1_000_000, "gpt-4o-mini") == pytest.approx(0.75)
    assert parse_json_object('sure: {"a": 1} done') == {"a": 1}
    assert parse_json_object("{bad}") is None
    assert parse_json_object("none") is None
    assert ScriptedLLM({}).generate("anything", max_tokens=5).text == "{}"
