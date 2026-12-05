"""Search-engine URL builders and result parsing for the browser observer."""
from __future__ import annotations

import base64
import re
import urllib.parse
from dataclasses import dataclass
from html.parser import HTMLParser

SEARCH_ENGINES = frozenset({"duckduckgo", "bing", "google"})
_INTERNAL = ("duckduckgo.com", "bing.com", "google.com", "microsoft.com")


def _target_url(href: str) -> str:
    """Decode common search-engine redirect URLs to the target URL."""
    parsed = urllib.parse.urlsplit(href)
    query = urllib.parse.parse_qs(parsed.query)
    if "u" in query and query["u"] and query["u"][0].startswith("a1"):
        encoded = query["u"][0][2:]
        try:
            padded = encoded + "=" * (-len(encoded) % 4)
            return base64.urlsafe_b64decode(padded).decode("utf-8", "replace")
        except (ValueError, UnicodeDecodeError):
            pass
    for key in ("uddg", "q", "url"):
        if key in query and query[key]:
            candidate = urllib.parse.unquote(query[key][0])
            if candidate.startswith("http"):
                return candidate
    return href


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url,
                "snippet": self.snippet}


def search_url(query: str, engine: str = "duckduckgo") -> str:
    if engine not in SEARCH_ENGINES:
        raise ValueError(f"unknown search engine {engine!r}")
    encoded = urllib.parse.quote_plus(query)
    if engine == "duckduckgo":
        return f"https://duckduckgo.com/html/?q={encoded}"
    if engine == "bing":
        return f"https://www.bing.com/search?q={encoded}"
    return f"https://www.google.com/search?q={encoded}"


class _ResultParser(HTMLParser):
    def __init__(self, engine: str) -> None:
        super().__init__(convert_charrefs=True)
        self.engine = engine
        self.results: list[SearchResult] = []
        self._href: str | None = None
        self._classes: set[str] = set()
        self._text: list[str] = []
        self._in_h2 = 0
        self._h2_text: list[str] = []
        self._h2_href: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value or "" for key, value in attrs}
        if tag == "a":
            self._href = values.get("href")
            self._classes = set(values.get("class", "").split())
            self._text = []
        elif tag == "h2":
            self._in_h2 += 1
            self._h2_text = []
            self._h2_href = None

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href:
            title = re.sub(r"\s+", " ", " ".join(self._text)).strip()
            href = _target_url(self._href)
            if self.engine == "duckduckgo":
                if "result__a" not in self._classes:
                    self._href = None
                    return
            elif self.engine == "bing":
                if not self._in_h2:
                    self._href = None
                    return
            if href.startswith("//"):
                href = "https:" + href
            if href.startswith("http") and not any(
                    domain in href for domain in _INTERNAL) and title:
                self.results.append(SearchResult(title, href))
            self._href = None
            self._classes = set()
            self._text = []
        elif tag == "h2" and self._in_h2:
            self._in_h2 -= 1

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)
        if self._in_h2:
            self._h2_text.append(data)


def parse_search_results(html: str, engine: str = "duckduckgo",
                         max_results: int = 20) -> list[SearchResult]:
    if engine not in SEARCH_ENGINES:
        raise ValueError(f"unknown search engine {engine!r}")
    if max_results < 1:
        raise ValueError("max_results must be positive")
    parser = _ResultParser(engine)
    parser.feed(html)
    parser.close()
    seen: set[str] = set()
    results: list[SearchResult] = []
    for result in parser.results:
        if result.url in seen:
            continue
        seen.add(result.url)
        results.append(result)
        if len(results) >= max_results:
            break
    return results
