"""Autonomous browser observation: search, open, extract, follow links."""
from __future__ import annotations

import hashlib
import urllib.parse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from ..observation.claims import Claim
from ..observation.concepts import ConceptGraph
from ..web.claims import extract_web_claims
from ..web.fetch import WebDocument
from ..web.html import WebPage, extract_page
from ..web.observer import add_page_concepts
from ..web.policy import WebPolicy
from .policy import BrowserPolicy
from .search import SearchResult
from .selenium_browser import SeleniumBrowser


_SKIP_HOSTS = frozenset({
    "facebook.com", "www.facebook.com", "twitter.com", "www.twitter.com",
    "x.com", "instagram.com", "www.instagram.com", "linkedin.com",
    "www.linkedin.com", "youtube.com", "www.youtube.com", "tiktok.com",
    "www.tiktok.com", "pinterest.com", "www.pinterest.com",
})
_SKIP_PATH_PARTS = (
    "/login", "/signin", "/signup", "/register", "/account", "/cart",
    "/checkout", "/privacy", "/terms", "/cookie", "/search", "/tag/",
    "/category/", "/author/", "/feed", "/rss",
)
_SKIP_SUFFIXES = (
    ".pdf", ".zip", ".gz", ".tar", ".jpg", ".jpeg", ".png", ".gif",
    ".webp", ".svg", ".mp4", ".mp3", ".avi", ".mov",
)


def _useful_link(link: str, seed_hosts: set[str | None],
                 same_site_only: bool) -> bool:
    parsed = urllib.parse.urlsplit(link)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.hostname in _SKIP_HOSTS:
        return False
    if same_site_only and parsed.hostname not in seed_hosts:
        return False
    path = parsed.path.lower()
    if any(part in path for part in _SKIP_PATH_PARTS):
        return False
    if any(path.endswith(suffix) for suffix in _SKIP_SUFFIXES):
        return False
    return True


@dataclass
class BrowserObservationReport:
    queries: list[str] = field(default_factory=list)
    search_results: list[SearchResult] = field(default_factory=list)
    pages: list[WebPage] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    concept_graph: ConceptGraph = field(
        default_factory=lambda: ConceptGraph(10000, 50000))
    errors: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "queries": list(self.queries),
            "search_results": [result.to_dict()
                               for result in self.search_results],
            "pages": [page.to_dict() for page in self.pages],
            "claims": [claim.to_dict() for claim in self.claims],
            "concept_graph": self.concept_graph.to_dict(),
            "errors": list(self.errors),
        }


class BrowserObserver:
    def __init__(self, policy: BrowserPolicy | None = None,
                 browser: Any | None = None,
                 memory: Any | None = None) -> None:
        self.policy = policy or BrowserPolicy()
        self.browser = browser or SeleniumBrowser(self.policy)
        self.memory = memory

    def _process(self, url: str, source: str, final_url: str,
                 report: BrowserObservationReport) -> WebPage | None:
        if len(source) > self.policy.max_page_chars:
            report.errors.append({
                "url": url,
                "error": f"page source exceeds {self.policy.max_page_chars} chars"})
            return None
        body = source.encode("utf-8", errors="replace")
        document = WebDocument(
            url=url, final_url=final_url, status=200,
            content_type="text/html",
            sha256=hashlib.sha256(body).hexdigest(),
            fetched_at=datetime.now(timezone.utc).isoformat(),
            body=body)
        extraction_policy = WebPolicy()
        page = extract_page(document, extraction_policy)
        report.pages.append(page)
        page_claims = extract_web_claims(page, extraction_policy)
        report.claims.extend(page_claims)
        add_page_concepts(page, report.concept_graph)
        if self.memory is not None:
            payload = page.to_dict()
            payload["claims"] = [claim.to_dict() for claim in page_claims]
            self.memory.put(
                f"web_observation:{page.sha256[:24]}", 3,
                "web_observation", page.url, payload,
                provenance=f"browser:{page.url}")
        return page

    def observe(self, seeds: Iterable[str], *,
                max_pages: int | None = None,
                max_depth: int | None = None,
                report: BrowserObservationReport | None = None) -> BrowserObservationReport:
        normalized = [urllib.parse.urldefrag(url.strip())[0]
                      for url in seeds if url.strip()]
        if not normalized:
            raise ValueError("at least one seed URL is required")
        report = report or BrowserObservationReport()
        limit = max_pages or self.policy.max_pages
        depth_limit = self.policy.max_depth if max_depth is None else max_depth
        seed_hosts = {urllib.parse.urlsplit(url).hostname for url in normalized}
        usable_seeds = [url for url in normalized
                        if _useful_link(url, seed_hosts, False)]
        if not usable_seeds:
            report.errors.append({
                "url": normalized[0],
                "error": "no usable seed URL after quality filtering"})
            return report
        queue: deque[tuple[str, int]] = deque((url, 0) for url in usable_seeds)
        seen: set[str] = set()
        per_host_limit = max(2, limit // max(len(seed_hosts), 1))
        host_counts: dict[str | None, int] = {}
        while queue and len(report.pages) < limit:
            url, depth = queue.popleft()
            if url in seen:
                continue
            seen.add(url)
            host = urllib.parse.urlsplit(url).hostname
            if host_counts.get(host, 0) >= per_host_limit:
                continue
            host_counts[host] = host_counts.get(host, 0) + 1
            try:
                source, _title, final_url = self.browser.open(url)
                page = self._process(url, source, final_url, report)
            except Exception as exc:
                report.errors.append({"url": url, "error": str(exc)})
                continue
            if page is None or depth >= depth_limit:
                continue
            for link in page.links:
                if link in seen:
                    continue
                if not _useful_link(link, seed_hosts,
                                    self.policy.same_site_only):
                    continue
                queue.append((link, depth + 1))
        return report

    def observe_domain(self, domain: str,
                       queries: Iterable[str] | None = None) -> BrowserObservationReport:
        if not domain:
            raise ValueError("domain must not be empty")
        selected = list(queries) if queries else [
            domain, f"{domain} mechanism", f"{domain} data",
            f"{domain} review"]
        report = BrowserObservationReport(queries=selected)
        urls: list[str] = []
        for query in selected:
            try:
                results = self.browser.search(query)
            except Exception as exc:
                report.errors.append({"url": query, "error": str(exc)})
                continue
            report.search_results.extend(results)
            for result in results:
                if result.url not in urls:
                    urls.append(result.url)
        if not urls:
            report.errors.append({
                "url": domain,
                "error": "search returned no result URLs"})
            return report
        return self.observe(urls, report=report)
