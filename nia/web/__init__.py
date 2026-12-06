"""Open-world web observation: fetch, extract, claims and concepts."""
from .claims import extract_web_claims
from .fetch import WebDocument, WebFetchError, WebFetcher
from .html import WebPage, WebTable, extract_page
from .observer import WebObservationReport, WebObserver
from .policy import WebPolicy
from .prose import extract_prose_claims, extract_prose_relations

__all__ = [
    "WebDocument", "WebFetchError", "WebFetcher",
    "WebPage", "WebTable", "extract_page",
    "WebObservationReport", "WebObserver", "WebPolicy",
    "extract_web_claims", "extract_prose_claims",
    "extract_prose_relations",
]
