"""Bounded acquisition of structured evidence from allowlisted remote sources.

The internet is not a data lake.  A remote source enters NIA only when all of
the following hold:

* its host is explicitly allowlisted (there is no default host);
* the scheme is allowlisted (``https`` by default);
* the URL carries no credentials, no fragment and no non-default port;
* the response is at most ``max_bytes``;
* the content type maps to a format NIA already validates (CSV, TSV,
  whitespace table, Parquet or Arrow);
* the bytes fit a caller-supplied :class:`~nia.data.schema.DatasetSchema`.

The transport never follows redirects: a 3xx response is rejected instead of
being fetched from a host that was never allowlisted.  Every accepted fetch is
identified by a SHA-256 digest and a UTC timestamp in the dataset provenance,
so a mechanism can always be traced to the exact evidence that produced it.

This module acquires *evidence*, not raw data for storage.  The body lives in
memory only; the returned dataset is validated and the evidence archive stays
bounded, as required by the vision.
"""
from __future__ import annotations

import hashlib
import ipaddress
import http.client
import ssl
import tempfile
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .dataset import Dataset
from .io import CsvLayout, read_dataset
from .json_records import JsonRecordsLayout, read_json_records_bytes
from .schema import DatasetSchema

DEFAULT_MAX_BYTES = 64 * 1024 * 1024
_READ_CHUNK = 64 * 1024
_DEFAULT_PORTS = {"https": 443, "http": 80}
# Content types with a fixed on-disk format.  ``None`` means "resolve from the
# URL suffix" and is used for generic binary or plain-text responses.
_CONTENT_FORMATS: dict[str, str | None] = {
    "text/csv": ".csv",
    "application/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "application/vnd.apache.parquet": ".parquet",
    "application/parquet": ".parquet",
    "application/vnd.apache.arrow.file": ".arrow",
    "application/vnd.apache.arrow.stream": ".arrow",
    "application/octet-stream": None,
    "text/plain": None,
}
_ALLOWED_SUFFIXES = frozenset({".csv", ".tsv", ".rdb", ".parquet", ".arrow",
                               ".ipc", ".feather", ".dat", ".txt"})


def _is_private_host(host: str) -> bool:
    """True for loopback, link-local, private, reserved or multicast hosts."""
    normalized = host.strip().lower().rstrip(".")
    if normalized in {"localhost", "localhost.localdomain"}:
        return True
    if normalized.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return (address.is_private or address.is_loopback
            or address.is_link_local or address.is_reserved
            or address.is_multicast or address.is_unspecified)


class RemoteFetchError(RuntimeError):
    """Raised when a remote source violates the acquisition policy."""


@dataclass(frozen=True)
class RemotePolicy:
    """Explicit allowlist and hard limits for remote evidence acquisition."""

    allowed_hosts: frozenset[str]
    allowed_schemes: frozenset[str] = frozenset({"https"})
    max_bytes: int = DEFAULT_MAX_BYTES
    timeout_seconds: float = 30.0
    allow_private_hosts: bool = False

    def __post_init__(self) -> None:
        if not self.allowed_hosts:
            raise ValueError("allowed_hosts must not be empty")
        if not self.allowed_schemes:
            raise ValueError("allowed_schemes must not be empty")
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        for host in self.allowed_hosts:
            if not host or host != host.lower() or "/" in host or ":" in host:
                raise ValueError(f"invalid allowed host {host!r}")
            if _is_private_host(host) and not self.allow_private_hosts:
                raise ValueError(
                    f"private or loopback host {host!r} requires "
                    "allow_private_hosts=True")


@dataclass(frozen=True)
class RemoteSnapshot:
    """Immutable identity of one accepted fetch."""

    url: str
    content_type: str
    sha256: str
    fetched_at: str
    n_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "content_type": self.content_type,
            "sha256": self.sha256,
            "fetched_at": self.fetched_at,
            "n_bytes": self.n_bytes,
        }


@dataclass(frozen=True)
class RemoteDataset:
    """A validated dataset plus the snapshot that identifies its evidence."""

    dataset: Dataset
    snapshot: RemoteSnapshot


class HttpTransport(Protocol):
    """Low-level transport; it must not follow redirects."""

    def fetch(self, url: str, timeout_seconds: float,
              max_bytes: int) -> tuple[str, Mapping[str, str], bytes]:
        """Return ``(final_url, headers, body)`` for a single GET."""


def validate_url(url: str, policy: RemotePolicy) -> urllib.parse.SplitResult:
    """Reject a URL that is outside the acquisition policy."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.hostname is not None and _is_private_host(parsed.hostname)             and not policy.allow_private_hosts:
        raise RemoteFetchError(
            f"private or loopback host {parsed.hostname!r} is not allowed")
    if parsed.scheme not in policy.allowed_schemes:
        raise RemoteFetchError(
            f"scheme {parsed.scheme!r} is not allowed; "
            f"allowed: {sorted(policy.allowed_schemes)}")
    if parsed.username is not None or parsed.password is not None:
        raise RemoteFetchError("credentials in the URL are not allowed")
    host = parsed.hostname
    if host is None:
        raise RemoteFetchError(f"URL has no host: {url!r}")
    host = host.lower()
    if host not in policy.allowed_hosts:
        raise RemoteFetchError(f"host {host!r} is not in the allowlist")
    try:
        port = parsed.port
    except ValueError as exc:
        raise RemoteFetchError(f"invalid port in {url!r}") from exc
    if port is not None and port != _DEFAULT_PORTS.get(parsed.scheme):
        raise RemoteFetchError(f"non-default port {port} is not allowed")
    if parsed.fragment:
        raise RemoteFetchError("URL fragments are not allowed")
    return parsed


def _suffix_for(content_type: str, url: str,
                override: str | None = None) -> str:
    if override is not None:
        if override not in _ALLOWED_SUFFIXES:
            raise RemoteFetchError(
                f"unsupported format suffix {override!r}")
        return override
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type not in _CONTENT_FORMATS:
        raise RemoteFetchError(
            f"unsupported content type {content_type!r} for {url}")
    suffix = _CONTENT_FORMATS[media_type]
    if suffix is None:
        suffix = Path(urllib.parse.urlsplit(url).path).suffix.lower()
        if suffix not in _ALLOWED_SUFFIXES:
            raise RemoteFetchError(
                f"cannot infer a supported format from {url!r}")
    return suffix


def _same_url(left: str, right: str) -> bool:
    a = urllib.parse.urlsplit(left)
    b = urllib.parse.urlsplit(right)
    return (a.scheme, a.netloc.lower(), a.path, a.query) == (
        b.scheme, b.netloc.lower(), b.path, b.query)


class HttpClientTransport:
    """Standard-library transport that cannot follow a redirect."""

    def fetch(self, url: str, timeout_seconds: float,
              max_bytes: int) -> tuple[str, Mapping[str, str], bytes]:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname
        if host is None:
            raise RemoteFetchError(f"URL has no host: {url!r}")
        if parsed.scheme not in _DEFAULT_PORTS:
            raise RemoteFetchError(f"unsupported scheme {parsed.scheme!r}")
        port = parsed.port or _DEFAULT_PORTS[parsed.scheme]
        target = urllib.parse.urlunsplit(
            ("", "", parsed.path or "/", parsed.query, ""))
        if parsed.scheme == "https":
            connection: http.client.HTTPConnection = http.client.HTTPSConnection(
                host, port, timeout=timeout_seconds,
                context=ssl.create_default_context())
        else:
            connection = http.client.HTTPConnection(
                host, port, timeout=timeout_seconds)
        try:
            connection.request(
                "GET", target,
                headers={"User-Agent": "NIA/0.1 structured-evidence"})
            response = connection.getresponse()
            if response.status != 200:
                raise RemoteFetchError(
                    f"HTTP {response.status} for {url}; redirects are not "
                    "followed and non-200 responses are rejected")
            headers = {name.lower(): value
                       for name, value in response.getheaders()}
            declared = headers.get("content-length")
            if declared is not None:
                try:
                    if int(declared) > max_bytes:
                        raise RemoteFetchError(
                            f"declared content length {declared} exceeds "
                            f"max_bytes {max_bytes}")
                except ValueError:
                    pass
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(_READ_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise RemoteFetchError(
                        f"response exceeds max_bytes {max_bytes}")
                chunks.append(chunk)
            return url, headers, b"".join(chunks)
        except RemoteFetchError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise RemoteFetchError(f"fetch failed for {url}: {exc}") from exc
        finally:
            connection.close()


def fetch_dataset(url: str, schema: DatasetSchema, policy: RemotePolicy,
                  transport: HttpTransport | None = None,
                  layout: CsvLayout | None = None,
                  suffix: str | None = None,
                  json_layout: JsonRecordsLayout | None = None) -> RemoteDataset:
    """Fetch, bound, hash and validate one remote dataset."""
    validate_url(url, policy)
    active = transport or HttpClientTransport()
    final_url, headers, body = active.fetch(
        url, policy.timeout_seconds, policy.max_bytes)
    if not _same_url(url, final_url):
        raise RemoteFetchError(
            f"redirect is not allowed: {url!r} -> {final_url!r}")
    if len(body) > policy.max_bytes:
        raise RemoteFetchError(
            f"response body {len(body)} exceeds max_bytes {policy.max_bytes}")
    content_type = headers.get("content-type", "")
    digest = hashlib.sha256(body).hexdigest()
    fetched_at = datetime.now(timezone.utc).isoformat()
    provenance = (
        f"remote:{url} sha256={digest} fetched_at={fetched_at} "
        f"content_type={content_type}")
    if json_layout is not None:
        dataset = read_json_records_bytes(body, schema, json_layout, provenance)
    else:
        resolved_suffix = _suffix_for(content_type, url, suffix)
        with tempfile.NamedTemporaryFile(suffix=resolved_suffix) as handle:
            handle.write(body)
            handle.flush()
            dataset = read_dataset(handle.name, schema, provenance=provenance,
                                   layout=layout)
    snapshot = RemoteSnapshot(
        url=url, content_type=content_type, sha256=digest,
        fetched_at=fetched_at, n_bytes=len(body))
    return RemoteDataset(dataset=dataset, snapshot=snapshot)
