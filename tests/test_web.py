import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from nia.memory import MemoryStore
from nia.web import (
    WebFetchError, WebFetcher, WebObserver, WebPolicy,
)
from nia.web.__main__ import main as web_main


ROOT_HTML = b"""<!doctype html>
<html><head>
<title>Open World Test</title>
<meta name="description" content="A page about the real world.">
<script type="application/ld+json">
{"@context":"https://schema.org","@type":"Place","name":"Berlin",
 "population":3700000,"containedInPlace":"Germany"}
</script>
</head><body>
<h1>Berlin</h1>
<p>Berlin is a city in Germany. The measurement is 12.5 degrees.</p>
<table><tr><th>year</th><th>population</th></tr>
<tr><td>2020</td><td>3600000</td></tr>
<tr><td>2024</td><td>3700000</td></tr></table>
<a href="/child">child</a>
<a href="/private">private</a>
<a href="https://example.org/external">external</a>
</body></html>"""

CHILD_HTML = b"""<html><head><title>Child</title></head>
<body><p>Child page about Berlin.</p></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/robots.txt":
            body = b"User-agent: *\nDisallow: /private\n"
            self._send(body, "text/plain")
        elif self.path == "/":
            self._send(ROOT_HTML, "text/html")
        elif self.path == "/child":
            self._send(CHILD_HTML, "text/html")
        elif self.path == "/private":
            self._send(b"<html><title>Private</title></html>", "text/html")
        elif self.path == "/large":
            self._send(b"x" * 5000, "text/html")
        elif self.path == "/binary":
            self._send(b"\x00\x01", "application/octet-stream")
        else:
            self._send(b"missing", "text/plain", status=404)

    def _send(self, body: bytes, content_type: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        thread.join(timeout=5)


def _policy(**overrides):
    values = {
        "allowed_schemes": frozenset({"http"}),
        "allow_private_hosts": True,
        "allow_nondefault_ports": True,
        "request_delay_seconds": 0.0,
        "max_pages": 5,
        "max_depth": 2,
        "same_site_only": True,
    }
    values.update(overrides)
    return WebPolicy(**values)


def test_open_web_observer_respects_robots_and_extracts_claims(server):
    memory = MemoryStore()
    observer = WebObserver(_policy(), memory=memory)
    report = observer.observe([server + "/"])
    urls = {page.url for page in report.pages}
    assert server + "/" in urls
    assert server + "/child" in urls
    assert server + "/private" not in urls
    assert any("robots.txt" in error["error"] for error in report.errors)
    claims = report.claims
    predicates = {claim.predicate for claim in claims}
    assert "title" in predicates
    assert "@type" in predicates
    assert "population" in predicates
    assert "table" in predicates
    assert "text_excerpt" in predicates
    page = next(page for page in report.pages if page.url == server + "/")
    assert page.title == "Open World Test"
    assert page.tables
    assert len(page.text_excerpt) <= 500
    assert "links_to" in {edge.relation
                          for edge in report.concept_graph.edges()}
    assert "mentions" in {edge.relation
                          for edge in report.concept_graph.edges()}
    stored = [item for item in memory.items_in_tier(3)
              if item.kind == "web_observation"]
    assert stored
    assert "body" not in stored[0].payload
    payload = report.to_dict()
    assert "body" not in json.dumps(payload)
    memory.close()


def test_open_web_observer_bounds_pages_and_depth(server):
    one_page = WebObserver(_policy(max_pages=1)).observe([server + "/"])
    assert len(one_page.pages) == 1
    no_depth = WebObserver(_policy(max_depth=0)).observe([server + "/"])
    assert len(no_depth.pages) == 1
    assert no_depth.pages[0].url == server + "/"


def test_web_fetcher_rejects_private_hosts_and_bad_schemes(server):
    with pytest.raises(WebFetchError):
        WebFetcher(WebPolicy()).fetch(server + "/")
    with pytest.raises(WebFetchError):
        WebFetcher(_policy(allow_private_hosts=False)).fetch(server + "/")
    with pytest.raises(WebFetchError):
        WebFetcher(_policy()).fetch("ftp://example.org/file")


def test_web_fetcher_enforces_max_bytes_and_content_type(server):
    with pytest.raises(WebFetchError):
        WebFetcher(_policy(max_bytes=100)).fetch(server + "/large")
    with pytest.raises(WebFetchError):
        WebFetcher(_policy()).fetch(server + "/binary")


def test_web_cli_observes_and_emits_json(server, capsys):
    assert web_main([
        "--seed", server + "/", "--allow-http", "--allow-private",
        "--allow-nondefault-ports", "--max-pages", "2",
        "--request-delay", "0", "--json",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pages"]
    assert payload["claims"]


def test_open_web_observer_caches_pages(server):
    observer = WebObserver(_policy(cache_seconds=300))
    first = observer.observe([server + "/"])
    second = observer.observe([server + "/"])
    assert first.pages
    assert second.pages == []
    assert second.skipped_cached == 1
    fresh = WebObserver(_policy(cache_seconds=0))
    fresh.observe([server + "/"])
    again = fresh.observe([server + "/"])
    assert again.pages
