"""Open-web HTTP fetcher with robots, pacing, SSRF and size controls."""
from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..data.remote import _is_private_host
from .policy import WebPolicy


class WebFetchError(RuntimeError):
    """Raised when a URL violates the open-web observation policy."""


@dataclass
class WebDocument:
    url: str
    final_url: str
    status: int
    content_type: str
    sha256: str
    fetched_at: str
    body: bytes = field(repr=False)
    headers: dict[str, str] = field(default_factory=dict)

    def text(self) -> str:
        charset = "utf-8"
        content_type = self.headers.get("content-type", "")
        for part in content_type.split(";")[1:]:
            key, _, value = part.strip().partition("=")
            if key.lower() == "charset" and value:
                charset = value.strip("\"'")
                break
        return self.body.decode(charset, errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "final_url": self.final_url,
            "status": self.status,
            "content_type": self.content_type,
            "sha256": self.sha256,
            "fetched_at": self.fetched_at,
            "bytes": len(self.body),
        }


class _LimitedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, max_redirects: int) -> None:
        self.max_redirects = max_redirects
        self.count = 0

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> Any:
        self.count += 1
        if self.count > self.max_redirects:
            raise WebFetchError(
                f"too many redirects (> {self.max_redirects})")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class WebFetcher:
    def __init__(self, policy: WebPolicy | None = None) -> None:
        self.policy = policy or WebPolicy()
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def _validate_url(self, url: str) -> urllib.parse.SplitResult:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in self.policy.allowed_schemes:
            raise WebFetchError(
                f"scheme {parsed.scheme!r} is not allowed")
        if parsed.username or parsed.password:
            raise WebFetchError("URL credentials are not allowed")
        if parsed.fragment:
            raise WebFetchError("URL fragments are not allowed")
        if not parsed.hostname:
            raise WebFetchError("URL has no host")
        default_port = 443 if parsed.scheme == "https" else 80
        if (parsed.port is not None and parsed.port != default_port
                and not self.policy.allow_nondefault_ports):
            raise WebFetchError("non-default ports are not allowed")
        if _is_private_host(parsed.hostname) and not self.policy.allow_private_hosts:
            raise WebFetchError(
                f"private or loopback host {parsed.hostname!r} is not allowed")
        return parsed

    def _robots_for(self, parsed: urllib.parse.SplitResult
                    ) -> urllib.robotparser.RobotFileParser | None:
        if not self.policy.respect_robots:
            return None
        host = parsed.netloc
        if host in self._robots:
            return self._robots[host]
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        parser: urllib.robotparser.RobotFileParser | None = (
            urllib.robotparser.RobotFileParser())
        try:
            request = urllib.request.Request(
                robots_url, headers={"User-Agent": self.policy.user_agent})
            with urllib.request.urlopen(
                    request, timeout=self.policy.timeout_seconds) as response:
                text = response.read(512 * 1024).decode("utf-8", "replace")
            assert parser is not None
            parser.parse(text.splitlines())
        except (OSError, urllib.error.URLError, ValueError):
            parser = None
        self._robots[host] = parser
        return parser

    def _pace(self, host: str, robots: urllib.robotparser.RobotFileParser | None) -> None:
        delay = self.policy.request_delay_seconds
        if robots is not None:
            crawl_delay = robots.crawl_delay(self.policy.user_agent)
            if crawl_delay is not None:
                delay = max(delay, float(crawl_delay))
        last = self._last_request.get(host)
        if last is not None:
            remaining = delay - (time.monotonic() - last)
            if remaining > 0.0:
                time.sleep(remaining)
        self._last_request[host] = time.monotonic()

    def fetch(self, url: str) -> WebDocument:
        parsed = self._validate_url(url)
        robots = self._robots_for(parsed)
        if robots is not None and not robots.can_fetch(
                self.policy.user_agent, url):
            raise WebFetchError(f"robots.txt disallows {url!r}")
        self._pace(parsed.netloc, robots)
        redirect = _LimitedRedirectHandler(self.policy.max_redirects)
        opener = urllib.request.build_opener(redirect)
        request = urllib.request.Request(
            url, headers={"User-Agent": self.policy.user_agent,
                          "Accept": ", ".join(sorted(
                              self.policy.allowed_content_types))})
        try:
            with opener.open(request, timeout=self.policy.timeout_seconds) as response:
                final_url = response.geturl()
                final = urllib.parse.urlsplit(final_url)
                if _is_private_host(final.hostname or "") \
                        and not self.policy.allow_private_hosts:
                    raise WebFetchError("redirected to a private host")
                content_type = response.headers.get_content_type().lower()
                if content_type not in self.policy.allowed_content_types:
                    raise WebFetchError(
                        f"content type {content_type!r} is not allowed")
                body = response.read(self.policy.max_bytes + 1)
                if len(body) > self.policy.max_bytes:
                    raise WebFetchError(
                        f"response exceeds max_bytes={self.policy.max_bytes}")
                headers = {key.lower(): value
                           for key, value in response.headers.items()}
                return WebDocument(
                    url=url, final_url=final_url,
                    status=int(getattr(response, "status", 200)),
                    content_type=content_type,
                    sha256=hashlib.sha256(body).hexdigest(),
                    fetched_at=datetime.now(timezone.utc).isoformat(),
                    body=body, headers=headers)
        except WebFetchError:
            raise
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise WebFetchError(f"fetch failed: {exc}") from exc
