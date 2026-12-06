import pytest

from nia.browser import (
    BrowserObserver, BrowserPolicy, SearchResult, parse_search_results,
)
from nia.domain import DomainExplorer, DomainStore
from nia.memory import MemoryStore


SEARCH_HTML = """<html><body>
<a class="result__a" href="https://example.org/pop">Population data</a>
<a class="result__a" href="https://example.org/other">Other result</a>
<a href="https://duckduckgo.com/settings">Settings</a>
</body></html>"""

PAGE_HTML = """<html><head><title>Population</title></head><body>
<table><tr><th>x (m)</th><th>y (m)</th></tr>
""" + "".join(
    f"<tr><td>{index}</td><td>{2 * index + 1}</td></tr>"
    for index in range(1, 31)) + """</table>
<a href="https://example.org/child">child</a>
</body></html>"""

CHILD_HTML = "<html><head><title>Child</title></head><body>child</body></html>"


class FakeBrowser:
    def __init__(self) -> None:
        self.opened: list[str] = []
        self.queries: list[str] = []
        self.closed = False

    def search(self, query: str) -> list[SearchResult]:
        self.queries.append(query)
        return [SearchResult("Population", "https://example.org/pop")]

    def open(self, url: str) -> tuple[str, str, str]:
        self.opened.append(url)
        if url == "https://example.org/pop":
            return PAGE_HTML, "Population", url
        if url == "https://example.org/child":
            return CHILD_HTML, "Child", url
        raise RuntimeError(f"unexpected URL {url}")

    def close(self) -> None:
        self.closed = True


def test_parse_search_results_filters_search_engine_links():
    results = parse_search_results(SEARCH_HTML, "duckduckgo")
    assert [result.url for result in results] == [
        "https://example.org/pop", "https://example.org/other"]


def test_browser_policy_requires_explicit_existing_profile():
    with pytest.raises(ValueError):
        BrowserPolicy(use_existing_profile=True)
    policy = BrowserPolicy(profile_dir="/tmp/profile",
                           use_existing_profile=True)
    assert policy.use_existing_profile


def test_browser_observer_searches_opens_and_extracts(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    browser = FakeBrowser()
    observer = BrowserObserver(
        BrowserPolicy(max_pages=5, max_depth=1, same_site_only=True),
        browser=browser, memory=memory)
    report = observer.observe_domain("population", ["population"])
    assert report.queries == ["population"]
    assert report.search_results
    assert len(report.pages) == 2
    assert "https://example.org/child" in browser.opened
    assert report.claims
    assert any("web_observation" == item.kind
               for item in memory.items_in_tier(3))
    assert report.concept_graph.nodes()
    memory.close()


def test_domain_explorer_uses_browser_without_seeds(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    store = DomainStore(memory)
    browser = FakeBrowser()
    observer = BrowserObserver(
        BrowserPolicy(max_pages=5, max_depth=0), browser=browser)
    explorer = DomainExplorer(store)
    session = explorer.create("population", [], "domain_only")
    explorer.explore(session, browser_observer=observer,
                     queries=["population"])
    assert session.mechanisms
    assert session.metadata["web_queries"] == ["population"]
    assert browser.queries == ["population"]
    memory.close()


def test_browser_observer_skips_low_quality_links(tmp_path):
    class LowQualityBrowser(FakeBrowser):
        def open(self, url: str) -> tuple[str, str, str]:
            self.opened.append(url)
            if url == "https://example.org/pop":
                html = PAGE_HTML.replace(
                    '<a href="https://example.org/child">child</a>',
                    '<a href="https://example.org/login">login</a>'
                    '<a href="https://example.org/paper.pdf">paper</a>'
                    '<a href="https://facebook.com/page">social</a>')
                return html, "Population", url
            raise RuntimeError(f"unexpected URL {url}")

    memory = MemoryStore(tmp_path / "memory.sqlite")
    browser = LowQualityBrowser()
    observer = BrowserObserver(
        BrowserPolicy(max_pages=5, max_depth=1, same_site_only=False),
        browser=browser, memory=memory)
    report = observer.observe(["https://example.org/pop"])
    assert report.pages
    assert "https://example.org/login" not in browser.opened
    assert "https://example.org/paper.pdf" not in browser.opened
    assert "https://facebook.com/page" not in browser.opened
    memory.close()
