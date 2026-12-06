"""Extract structured, provenance-carrying claims from a web page.

A web claim is a candidate fact, not a truth.  It records its URL, content
hash, declared or unknown licence and a bounded value.  The mechanism engine
must test or falsify it; the web observer never treats it as knowledge.
"""
from __future__ import annotations

from typing import Any

from ..observation.claims import Claim
from .html import WebPage
from .policy import WebPolicy
from .prose import extract_prose_claims, extract_prose_relations


def _claim(page: WebPage, index: int, predicate: str, value: Any,
           confidence: float, details: dict[str, Any] | None = None) -> Claim:
    return Claim(
        id=f"web:{page.sha256[:16]}:{index}",
        kind="record",
        subject=page.url,
        predicate=predicate,
        object=value,
        source=page.url,
        citation=f"web:{page.url}",
        license="unknown",
        sha256=page.sha256,
        confidence=confidence,
        details=dict(details or {}))


def _walk_json_ld(value: Any, page: WebPage, claims: list[Claim],
                  policy: WebPolicy) -> None:
    if len(claims) >= policy.max_claims_per_page:
        return
    if isinstance(value, list):
        for item in value:
            _walk_json_ld(item, page, claims, policy)
        return
    if not isinstance(value, dict):
        return
    subject = value.get("name") or value.get("@id") or page.url
    entity_type = value.get("@type")
    if entity_type:
        claims.append(_claim(
            page, len(claims), "@type", entity_type, 0.7,
            {"subject": str(subject)}))
    for key, item in value.items():
        if key.startswith("@") or key in {"name", "@id"}:
            continue
        if isinstance(item, (str, int, float, bool)):
            claims.append(_claim(
                page, len(claims), str(key), item, 0.6,
                {"subject": str(subject), "json_ld": True}))
        elif isinstance(item, list) and item and all(
                isinstance(entry, (str, int, float, bool)) for entry in item):
            claims.append(_claim(
                page, len(claims), str(key), list(item), 0.5,
                {"subject": str(subject), "json_ld": True}))
        if len(claims) >= policy.max_claims_per_page:
            return


def extract_web_claims(page: WebPage,
                       policy: WebPolicy | None = None) -> list[Claim]:
    policy = policy or WebPolicy()
    claims: list[Claim] = []
    if page.title:
        claims.append(_claim(page, len(claims), "title", page.title, 0.6))
    for name in ("description", "keywords", "author"):
        if name in page.meta:
            claims.append(_claim(
                page, len(claims), name, page.meta[name], 0.5,
                {"meta": True}))
    for value in page.json_ld:
        _walk_json_ld(value, page, claims, policy)
    for index, table in enumerate(page.tables):
        if len(claims) >= policy.max_claims_per_page:
            break
        claims.append(_claim(
            page, len(claims), "table", {
                "index": index,
                "headers": list(table.headers),
                "rows": [list(row) for row in table.rows[:20]],
            }, 0.7, {"table": True}))
    if page.text_excerpt and len(claims) < policy.max_claims_per_page:
        claims.append(_claim(
            page, len(claims), "text_excerpt", page.text_excerpt, 0.2,
            {"bounded_excerpt": True,
             "note": "unstructured text; not a mechanism"}))
    if len(claims) < policy.max_claims_per_page:
        claims.extend(extract_prose_claims(
            page, policy, start_index=len(claims)))
    if len(claims) < policy.max_claims_per_page:
        claims.extend(extract_prose_relations(
            page, policy, start_index=len(claims)))
    return claims[:policy.max_claims_per_page]
