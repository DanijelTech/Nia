"""Deterministic prose sensor for candidate numeric claims.

This is a sensor, not a reasoning component.  It scans the bounded text
excerpt of a web page for explicit ``quantity ... value unit`` statements and
emits :class:`~nia.observation.claims.Claim` records marked as candidates.
No language model is involved, no page content is executed, and a prose claim
is never installed as a mechanism.  The mechanism engine must test or falsify
it like any other web claim.
"""
from __future__ import annotations

import re

from ..observation.claims import Claim
from .html import WebPage
from .policy import WebPolicy

_UNITS = (
    "kg/m^3", "kg/m3", "m/s^2", "m/s2", "m/s", "km/h", "mol/L", "kJ/mol",
    "kJ", "kW", "kPa", "MPa", "Pa", "J", "W", "V", "A", "Hz", "N",
    "°C", "°F", "K", "kg", "mg", "g", "km", "cm", "mm", "m", "ms", "s",
    "min", "h", "day", "days", "year", "years", "mol", "M", "ppm", "ppb",
    "dB", "bar", "atm", "L", "mL", "in", "ft", "mi", "lb", "%",
)
_UNIT_PATTERN = "|".join(
    re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True))
_NUMBER = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_QUANTITY = r"[A-Za-z][A-Za-z0-9 _\-]{1,48}?"
_PATTERNS = (
    re.compile(
        rf"(?P<quantity>{_QUANTITY})\s+"
        rf"(?:is|are|equals|=|at)\s+"
        rf"(?P<value>{_NUMBER})\s*(?P<unit>{_UNIT_PATTERN})(?![A-Za-z])",
        re.IGNORECASE),
    re.compile(
        rf"(?P<value>{_NUMBER})\s*(?P<unit>{_UNIT_PATTERN})(?![A-Za-z])\s+"
        rf"(?:for|of)\s+(?P<quantity>{_QUANTITY})",
        re.IGNORECASE),
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _normalise_quantity(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip(" ,;:-")
    if cleaned.lower().startswith("the "):
        cleaned = cleaned[4:]
    return cleaned


def _claim(page: WebPage, index: int, quantity: str, value: float,
           unit: str, sentence: str) -> Claim:
    return Claim(
        id=f"web:{page.sha256[:16]}:prose:{index}",
        kind="record",
        subject=page.url,
        predicate="prose_value",
        object=float(value),
        unit=unit,
        source=page.url,
        citation=f"web:{page.url}",
        license="unknown",
        sha256=page.sha256,
        confidence=0.3,
        details={
            "prose": True,
            "candidate": True,
            "quantity": quantity,
            "sentence": sentence[:300],
            "note": "unstructured prose; a candidate claim, not knowledge",
        },
    )


def extract_prose_claims(page: WebPage, policy: WebPolicy | None = None,
                         start_index: int = 0,
                         max_claims: int | None = None) -> list[Claim]:
    """Extract bounded candidate claims from a page's prose excerpt."""
    policy = policy or WebPolicy()
    if max_claims is None:
        max_claims = max(0, policy.max_claims_per_page - start_index)
    if max_claims <= 0 or not page.text_excerpt.strip():
        return []
    claims: list[Claim] = []
    for sentence in _SENTENCE.split(page.text_excerpt.strip()):
        if len(claims) >= max_claims:
            break
        used_spans: list[tuple[int, int]] = []
        for pattern in _PATTERNS:
            for match in pattern.finditer(sentence):
                if len(claims) >= max_claims:
                    break
                span = match.span()
                if any(start < span[1] and span[0] < end
                       for start, end in used_spans):
                    continue
                quantity = _normalise_quantity(match.group("quantity"))
                if not quantity or len(quantity.split()) > 6:
                    continue
                if any(char.isdigit() for char in quantity):
                    continue
                try:
                    value = float(match.group("value"))
                except ValueError:
                    continue
                used_spans.append(span)
                claims.append(_claim(
                    page, start_index + len(claims), quantity, value,
                    match.group("unit"), sentence))
    return claims
