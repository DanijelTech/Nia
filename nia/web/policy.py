"""Explicit policy for open-web observation.

The web is untrusted.  The policy keeps the observer honest and safe: public
HTTPS only by default, no credentials, no private/loopback hosts, bounded
bytes/pages/depth, robots.txt, request pacing and a content-type allowlist.
No page body is stored as knowledge; only bounded claims, tables and concepts
with provenance are kept.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WebPolicy:
    user_agent: str = "NIA-OpenWorldObserver/1.0 (+https://github.com/DanijelTech/Nia)"
    allowed_schemes: frozenset[str] = frozenset({"https"})
    allowed_content_types: frozenset[str] = frozenset({
        "text/html", "application/xhtml+xml",
        "application/json", "application/ld+json",
        "text/plain", "text/csv", "application/xml", "text/xml",
    })
    max_bytes: int = 2 * 1024 * 1024
    max_pages: int = 20
    max_depth: int = 1
    max_redirects: int = 5
    timeout_seconds: float = 20.0
    request_delay_seconds: float = 1.0
    cache_seconds: float = 300.0
    respect_robots: bool = True
    same_site_only: bool = True
    allow_private_hosts: bool = False
    allow_nondefault_ports: bool = False
    max_claims_per_page: int = 50
    max_table_rows: int = 100
    text_excerpt_chars: int = 500

    def __post_init__(self) -> None:
        if not self.user_agent:
            raise ValueError("user_agent must not be empty")
        if not self.allowed_schemes:
            raise ValueError("allowed_schemes must not be empty")
        if not self.allowed_content_types:
            raise ValueError("allowed_content_types must not be empty")
        for name in ("max_bytes", "max_pages", "max_redirects",
                     "max_claims_per_page", "max_table_rows",
                     "text_excerpt_chars"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        if self.request_delay_seconds < 0.0:
            raise ValueError("request_delay_seconds must be non-negative")
        if self.cache_seconds < 0.0:
            raise ValueError("cache_seconds must be non-negative")
