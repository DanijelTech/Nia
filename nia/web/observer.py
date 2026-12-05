"""Open-world observer: bounded crawl of public web pages into claims and concepts.

The observer is deliberately small and honest.  It follows links from explicit
seeds, respects robots.txt and pacing, keeps a bounded number of pages, and
stores only page metadata, bounded tables/excerpts, claims and a concept graph.
It never stores the full HTML body.
"""
from __future__ import annotations

import time
import urllib.parse
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..observation.claims import Claim
from ..observation.concepts import Concept, ConceptEdge, ConceptGraph
from .claims import extract_web_claims
from .fetch import WebFetchError, WebFetcher
from .html import WebPage, extract_page
from .policy import WebPolicy


@dataclass
class WebObservationReport:
    seeds: list[str]
    pages: list[WebPage] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    concept_graph: ConceptGraph = field(default_factory=ConceptGraph)
    errors: list[dict[str, str]] = field(default_factory=list)
    skipped_cached: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seeds": list(self.seeds),
            "pages": [page.to_dict() for page in self.pages],
            "claims": [claim.to_dict() for claim in self.claims],
            "concept_graph": self.concept_graph.to_dict(),
            "errors": list(self.errors),
            "skipped_cached": self.skipped_cached,
        }


class WebObserver:
    def __init__(
        self,
        policy: WebPolicy | None = None,
        *,
        memory: Any | None = None,
        fetcher: WebFetcher | None = None,
    ) -> None:
        self.policy = policy or WebPolicy()
        self.memory = memory
        self.fetcher = fetcher or WebFetcher(self.policy)
        self._cache: dict[str, tuple[float, WebPage, list[Claim]]] = {}

    @staticmethod
    def _normalize(url: str) -> str:
        return urllib.parse.urldefrag(url.strip())[0]

    def _add_concepts(self, page: WebPage,
                      graph: ConceptGraph) -> None:
        source_id = f"web:{page.url}"
        graph.add_node(Concept(
            source_id, page.url, "source", source=page.url,
            description=page.title or "web page",
            metadata={"sha256": page.sha256,
                      "content_type": page.content_type,
                      "final_url": page.final_url,
                      "license": "unknown"}))
        for link in page.links:
            target_id = f"web:{link}"
            graph.add_node(Concept(
                target_id, link, "source", source=link,
                description="linked web page"))
            graph.add_edge(ConceptEdge(
                source_id, target_id, "links_to",
                provenance=f"web:{page.url}"))
        entity_count = 0
        for payload in page.json_ld:
            stack = [payload]
            while stack and entity_count < 50:
                value = stack.pop()
                if isinstance(value, list):
                    stack.extend(value)
                    continue
                if not isinstance(value, dict):
                    continue
                entity_type = value.get("@type")
                name = value.get("name") or value.get("@id")
                if entity_type and name:
                    entity_id = f"entity:{entity_type}:{name}"
                    graph.add_node(Concept(
                        entity_id, str(name), "entity",
                        source=page.url,
                        metadata={"type": str(entity_type),
                                  "sha256": page.sha256}))
                    graph.add_edge(ConceptEdge(
                        source_id, entity_id, "mentions",
                        confidence=0.7,
                        provenance=f"web:{page.url}"))
                    entity_count += 1
                stack.extend(value.values())
        for index, table in enumerate(page.tables):
            for header in table.headers:
                if not header:
                    continue
                quantity_id = f"quantity:{page.url}:{index}:{header}"
                graph.add_node(Concept(
                    quantity_id, header, "quantity", source=page.url,
                    metadata={"table_index": index,
                              "sha256": page.sha256}))
                graph.add_edge(ConceptEdge(
                    source_id, quantity_id, "contains_table_column",
                    confidence=0.7,
                    provenance=f"web:{page.url}"))

    def observe(self, seeds: Iterable[str]) -> WebObservationReport:
        normalized = []
        for seed in seeds:
            value = self._normalize(seed)
            if value:
                normalized.append(value)
        if not normalized:
            raise ValueError("at least one seed URL is required")
        seed_hosts = {
            urllib.parse.urlsplit(seed).hostname for seed in normalized}
        queue: deque[tuple[str, int]] = deque((seed, 0) for seed in normalized)
        seen: set[str] = set()
        report = WebObservationReport(seeds=normalized)
        while queue and len(report.pages) < self.policy.max_pages:
            url, depth = queue.popleft()
            if url in seen:
                continue
            seen.add(url)
            cached = self._cache.get(url)
            if cached is not None and self.policy.cache_seconds > 0.0:
                age = time.monotonic() - cached[0]
                if age < self.policy.cache_seconds:
                    report.skipped_cached += 1
                    continue
            try:
                document = self.fetcher.fetch(url)
                page = extract_page(document, self.policy)
            except (WebFetchError, OSError, ValueError) as exc:
                report.errors.append({"url": url, "error": str(exc)})
                continue
            report.pages.append(page)
            page_claims = extract_web_claims(page, self.policy)
            report.claims.extend(page_claims)
            self._cache[url] = (time.monotonic(), page, page_claims)
            try:
                self._add_concepts(page, report.concept_graph)
            except ValueError as exc:
                report.errors.append({
                    "url": url, "error": f"concept graph limit: {exc}"})
            if self.memory is not None:
                payload = page.to_dict()
                payload["claims"] = [claim.to_dict()
                                     for claim in page_claims]
                self.memory.put(
                    f"web_observation:{page.sha256[:24]}", 3,
                    "web_observation", page.url, payload,
                    provenance=f"web:{page.url}")
            if depth >= self.policy.max_depth:
                continue
            for link in page.links:
                if link in seen:
                    continue
                host = urllib.parse.urlsplit(link).hostname
                if self.policy.same_site_only and host not in seed_hosts:
                    continue
                queue.append((link, depth + 1))
        return report
