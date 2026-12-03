import hashlib
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import numpy as np
import pytest

from nia.data import ColumnSpec, DatasetSchema
from nia.data.remote import (
    HttpClientTransport,
    RemoteFetchError,
    RemotePolicy,
    fetch_dataset,
    validate_url,
)


def _schema() -> DatasetSchema:
    return DatasetSchema(
        name="remote_toy",
        columns=[
            ColumnSpec("x", "m", role="input", minimum=-10.0, maximum=10.0),
            ColumnSpec("y", "m", role="target", minimum=-10.0, maximum=10.0),
        ],
        target="y",
        source="test",
        license="test",
        citation="test",
    )


def _policy(**overrides: Any) -> RemotePolicy:
    values: dict[str, Any] = {
        "allowed_hosts": frozenset({"data.example.org"}),
    }
    values.update(overrides)
    return RemotePolicy(**values)


class FakeTransport:
    def __init__(self, body: bytes, content_type: str = "text/csv",
                 final_url: str | None = None) -> None:
        self.body = body
        self.content_type = content_type
        self.final_url = final_url
        self.calls: list[tuple[str, float, int]] = []

    def fetch(self, url: str, timeout_seconds: float,
              max_bytes: int) -> tuple[str, dict[str, str], bytes]:
        self.calls.append((url, timeout_seconds, max_bytes))
        return self.final_url or url, {"content-type": self.content_type}, self.body


def test_policy_requires_an_explicit_allowlist():
    with pytest.raises(TypeError):
        RemotePolicy()  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        RemotePolicy(allowed_hosts=frozenset())


def test_fetch_dataset_parses_csv_and_records_snapshot():
    body = b"x,y\n1,2\n3,4\n"
    transport = FakeTransport(body)
    result = fetch_dataset(
        "https://data.example.org/toy.csv", _schema(), _policy(),
        transport=transport)
    assert np.allclose(result.dataset.data["x"], [1.0, 3.0])
    assert np.allclose(result.dataset.data["y"], [2.0, 4.0])
    assert result.snapshot.sha256 == hashlib.sha256(body).hexdigest()
    assert result.snapshot.n_bytes == len(body)
    assert "sha256=" in result.dataset.provenance
    assert "remote:https://data.example.org/toy.csv" in result.dataset.provenance
    assert transport.calls == [
        ("https://data.example.org/toy.csv", 30.0, 64 * 1024 * 1024)]


def test_host_outside_allowlist_is_rejected_before_fetch():
    transport = FakeTransport(b"x,y\n1,2\n")
    with pytest.raises(RemoteFetchError):
        fetch_dataset("https://evil.example/toy.csv", _schema(), _policy(),
                      transport=transport)
    assert transport.calls == []


def test_non_https_scheme_is_rejected():
    with pytest.raises(RemoteFetchError):
        validate_url("http://data.example.org/toy.csv", _policy())


def test_credentials_fragment_and_non_default_port_are_rejected():
    for url in (
        "https://user:secret@data.example.org/toy.csv",
        "https://data.example.org/toy.csv#fragment",
        "https://data.example.org:8443/toy.csv",
    ):
        with pytest.raises(RemoteFetchError):
            validate_url(url, _policy())


def test_redirect_is_rejected():
    transport = FakeTransport(
        b"x,y\n1,2\n", final_url="https://data.example.org/other.csv")
    with pytest.raises(RemoteFetchError):
        fetch_dataset("https://data.example.org/toy.csv", _schema(),
                      _policy(), transport=transport)


def test_oversized_body_is_rejected():
    with pytest.raises(RemoteFetchError):
        fetch_dataset("https://data.example.org/toy.csv", _schema(),
                      _policy(max_bytes=4), transport=FakeTransport(b"x,y\n1,2\n"))


def test_unsupported_content_type_is_rejected():
    with pytest.raises(RemoteFetchError):
        fetch_dataset(
            "https://data.example.org/toy.json", _schema(), _policy(),
            transport=FakeTransport(b"{}", "application/json"))


def test_schema_mismatch_is_rejected():
    with pytest.raises(ValueError):
        fetch_dataset("https://data.example.org/toy.csv", _schema(),
                      _policy(), transport=FakeTransport(b"a,b\n1,2\n"))


def test_plain_text_content_type_uses_the_url_suffix():
    result = fetch_dataset(
        "https://data.example.org/toy.csv", _schema(), _policy(),
        transport=FakeTransport(b"x,y\n1,2\n", "text/plain; charset=utf-8"))
    assert np.allclose(result.dataset.data["y"], [2.0])


def test_parquet_snapshot_roundtrip():
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table({"x": [1.0, 3.0], "y": [2.0, 4.0]})
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    body = sink.getvalue().to_pybytes()
    result = fetch_dataset(
        "https://data.example.org/toy.parquet", _schema(), _policy(),
        transport=FakeTransport(body, "application/vnd.apache.parquet"))
    assert np.allclose(result.dataset.data["x"], [1.0, 3.0])
    assert result.snapshot.sha256 == hashlib.sha256(body).hexdigest()


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/data.csv")
            self.end_headers()
            return
        body = b"x,y\n1,2\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/csv")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return None


def test_http_transport_reads_body_and_rejects_redirect():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    try:
        transport = HttpClientTransport()
        _, headers, body = transport.fetch(
            f"http://127.0.0.1:{port}/data.csv", 5.0, 1024)
        assert body == b"x,y\n1,2\n"
        assert headers["content-type"] == "text/csv"
        with pytest.raises(RemoteFetchError):
            transport.fetch(f"http://127.0.0.1:{port}/redirect", 5.0, 1024)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
