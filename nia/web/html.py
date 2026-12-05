"""Bounded HTML extraction: title, meta, links, JSON-LD, tables and excerpt.

Only a short text excerpt and structured extracts are retained.  The full HTML
body is never stored as knowledge.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

from .fetch import WebDocument
from .policy import WebPolicy


@dataclass
class WebTable:
    headers: list[str]
    rows: list[list[str]]

    def to_dict(self) -> dict[str, Any]:
        return {"headers": list(self.headers),
                "rows": [list(row) for row in self.rows]}


@dataclass
class WebPage:
    url: str
    final_url: str
    title: str
    meta: dict[str, str]
    links: list[str]
    json_ld: list[Any]
    tables: list[WebTable]
    text_excerpt: str
    content_type: str
    sha256: str
    fetched_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "final_url": self.final_url,
            "title": self.title,
            "meta": dict(self.meta),
            "links": list(self.links),
            "json_ld": list(self.json_ld),
            "tables": [table.to_dict() for table in self.tables],
            "text_excerpt": self.text_excerpt,
            "content_type": self.content_type,
            "sha256": self.sha256,
            "fetched_at": self.fetched_at,
        }


class _PageParser(HTMLParser):
    def __init__(self, policy: WebPolicy, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.policy = policy
        self.base_url = base_url
        self.title_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.links: list[str] = []
        self._link_set: set[str] = set()
        self.json_ld: list[Any] = []
        self.tables: list[WebTable] = []
        self._in_title = False
        self._in_jsonld = False
        self._jsonld_parts: list[str] = []
        self._in_script = False
        self._in_style = False
        self._table_rows: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell_parts: list[str] | None = None
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value for key, value in attrs}
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            name = values.get("name") or values.get("property")
            content = values.get("content")
            if name and content:
                self.meta[name.strip().lower()] = content.strip()
        elif tag == "a" and values.get("href"):
            href = (values.get("href") or "").strip()
            if href and not href.startswith(("#", "mailto:", "javascript:", "tel:")):
                absolute = urllib.parse.urldefrag(
                    urllib.parse.urljoin(self.base_url, href))[0]
                parsed = urllib.parse.urlsplit(absolute)
                if parsed.scheme in {"http", "https"} and absolute not in self._link_set:
                    self._link_set.add(absolute)
                    self.links.append(absolute)
        elif tag == "script":
            self._in_script = True
            if (values.get("type") or "").lower() == "application/ld+json":
                self._in_jsonld = True
                self._jsonld_parts = []
        elif tag == "style":
            self._in_style = True
        elif tag == "table":
            self._table_rows = []
        elif tag == "tr" and self._table_rows is not None:
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "script":
            if self._in_jsonld:
                payload = "".join(self._jsonld_parts).strip()
                if payload:
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError:
                        parsed = None
                    if parsed is not None and len(self.json_ld) < 10:
                        self.json_ld.append(parsed)
                self._in_jsonld = False
                self._jsonld_parts = []
            self._in_script = False
        elif tag == "style":
            self._in_style = False
        elif tag in {"td", "th"} and self._cell_parts is not None:
            if self._row is not None:
                self._row.append(_clean(" ".join(self._cell_parts)))
            self._cell_parts = None
        elif tag == "tr" and self._table_rows is not None and self._row is not None:
            if any(cell for cell in self._row):
                self._table_rows.append(self._row)
            self._row = None
        elif tag == "table" and self._table_rows is not None:
            if self._table_rows:
                headers = self._table_rows[0]
                rows = self._table_rows[1:self.policy.max_table_rows + 1]
                self.tables.append(WebTable(headers=headers, rows=rows))
            self._table_rows = None

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._in_jsonld:
            self._jsonld_parts.append(data)
        elif self._in_script or self._in_style:
            return
        if self._cell_parts is not None:
            self._cell_parts.append(data)
        else:
            self._text_parts.append(data)


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def extract_page(document: WebDocument, policy: WebPolicy | None = None) -> WebPage:
    policy = policy or WebPolicy()
    parser = _PageParser(policy, document.final_url)
    parser.feed(document.text())
    parser.close()
    title = _clean(" ".join(parser.title_parts))
    text = _clean(" ".join(parser._text_parts))
    excerpt = text[:policy.text_excerpt_chars]
    return WebPage(
        url=document.url,
        final_url=document.final_url,
        title=title,
        meta=parser.meta,
        links=parser.links[:200],
        json_ld=parser.json_ld,
        tables=parser.tables,
        text_excerpt=excerpt,
        content_type=document.content_type,
        sha256=document.sha256,
        fetched_at=document.fetched_at)
