"""Local browser automation with Chrome or Firefox via Selenium."""
from .observer import BrowserObservationReport, BrowserObserver
from .policy import BrowserPolicy
from .search import SearchResult, parse_search_results, search_url
from .selenium_browser import BrowserUnavailable, SeleniumBrowser

__all__ = [
    "BrowserObservationReport", "BrowserObserver", "BrowserPolicy",
    "SearchResult", "parse_search_results", "search_url",
    "BrowserUnavailable", "SeleniumBrowser",
]
