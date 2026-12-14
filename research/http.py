"""Polite HTTP client: robots.txt, per-host rate limits, retries and a disk cache.

Two kinds of request:

* ``kind="page"``: an ordinary web page. ``robots.txt`` of the host is fetched
  once, cached, and obeyed for our user agent; a disallowed URL raises
  :class:`RobotsDisallowed` and is never requested.
* ``kind="api"``: a documented public API (Wikipedia/Wikidata Action API, arXiv
  API). These are governed by the operator's API terms rather than by the
  crawler rules in robots.txt, so the check is skipped, but the same rate limit,
  identifying user agent and cache apply.

Responses are cached on disk by URL (``data/cache/http`` by default, git-ignored),
so evaluation reruns hit the network only for pages not seen before.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path
from typing import Literal

DEFAULT_USER_AGENT = os.environ.get(
    "RESEARCH_USER_AGENT",
    "langgraph-agent-pipeline-research/0.3 (open-source research agent; python-urllib)",
)
DEFAULT_CACHE_DIR = Path("data/cache/http")
# Minimum seconds between two requests to the same host. arXiv asks for 3 s;
# the Hugging Face datasets-server answers 429 to bursts.
HOST_INTERVALS: dict[str, float] = {"export.arxiv.org": 3.0, "datasets-server.huggingface.co": 3.0}
DEFAULT_INTERVAL = 1.0
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

Kind = Literal["page", "api"]


class FetchError(RuntimeError):
    """The URL could not be fetched."""


class RobotsDisallowed(FetchError):
    """robots.txt forbids our user agent from fetching this URL."""


class PoliteFetcher:
    """Thread-safe fetcher used by every research tool."""

    def __init__(
        self,
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        default_interval: float = DEFAULT_INTERVAL,
        host_intervals: dict[str, float] | None = None,
        timeout: float = 20.0,
        retries: int = 3,
        offline: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.user_agent = user_agent
        self.default_interval = default_interval
        self.host_intervals = dict(HOST_INTERVALS if host_intervals is None else host_intervals)
        self.timeout = timeout
        self.retries = retries
        self.offline = offline
        self.requests = 0  # network requests actually sent (cache hits excluded)
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}

    def get(self, url: str, kind: Kind = "page") -> str:
        """Return the body of ``url`` as text, from cache when possible."""
        cached = self._cache_read(url)
        if cached is not None:
            return cached
        if self.offline:
            raise FetchError(f"offline mode and not cached: {url}")
        if kind == "page" and not self.allowed(url):
            raise RobotsDisallowed(f"robots.txt disallows {url}")
        body = self._fetch(url)
        self._cache_write(url, body)
        return body

    def allowed(self, url: str) -> bool:
        """Return True if robots.txt of the URL's host lets our user agent fetch it."""
        parts = urllib.parse.urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self._lock:
            parser = self._robots.get(origin)
        if parser is None:
            parser = urllib.robotparser.RobotFileParser()
            try:
                parser.parse(self._fetch(f"{origin}/robots.txt").splitlines())
            except FetchError as exc:
                # RFC 9309: an unreachable robots.txt (5xx, network) means "disallow all";
                # a missing one (4xx) means "allow all".
                status = getattr(exc.__cause__, "code", 500)
                parser.parse([] if 400 <= status < 500 else ["User-agent: *", "Disallow: /"])
            with self._lock:
                self._robots[origin] = parser
        return parser.can_fetch(self.user_agent, url)

    def _host_lock(self, host: str) -> threading.Lock:
        with self._lock:
            lock = self._host_locks.setdefault(host, threading.Lock())
        return lock

    def _fetch(self, url: str) -> str:
        host = urllib.parse.urlsplit(url).netloc
        interval = self.host_intervals.get(host, self.default_interval)
        request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        last_error: Exception | None = None
        with self._host_lock(host):  # one request at a time per host
            for attempt in range(self.retries + 1):
                delay = self._last.get(host, 0.0) + interval * (2**attempt) - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                self._last[host] = time.monotonic()
                self.requests += 1
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                        raw: bytes = resp.read()
                        charset = resp.headers.get_content_charset() or "utf-8"
                    return raw.decode(charset, errors="replace")
                except urllib.error.HTTPError as exc:
                    last_error = exc
                    if exc.code not in RETRY_STATUSES:
                        break
                    retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                    if retry_after.isdigit():
                        self._last[host] = time.monotonic() + min(int(retry_after), 120)
                except (urllib.error.URLError, OSError) as exc:
                    last_error = exc
        raise FetchError(f"cannot fetch {url}: {last_error}") from last_error

    def _cache_path(self, url: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()}.json"

    def _cache_read(self, url: str) -> str | None:
        path = self._cache_path(url)
        if path is None or not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        body = entry.get("body") if isinstance(entry, dict) else None
        return body if isinstance(body, str) else None

    def _cache_write(self, url: str, body: str) -> None:
        path = self._cache_path(url)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"url": url, "body": body}), encoding="utf-8")
        os.replace(tmp, path)
