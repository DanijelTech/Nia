"""Command-line open-world observation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..memory import MemoryStore
from .observer import WebObserver
from .policy import WebPolicy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nia.web",
        description="Observe public web pages and extract bounded claims/concepts.")
    parser.add_argument("--seed", action="append", required=True,
                        help="seed URL (repeatable)")
    parser.add_argument("--max-pages", type=int, default=20)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--no-same-site", action="store_true",
                        help="follow links across sites")
    parser.add_argument("--request-delay", type=float, default=1.0)
    parser.add_argument("--cache-seconds", type=float, default=300.0)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024)
    parser.add_argument("--allow-http", action="store_true",
                        help="allow http:// as well as https://")
    parser.add_argument("--allow-private", action="store_true",
                        help="allow loopback/private hosts (tests only)")
    parser.add_argument("--allow-nondefault-ports", action="store_true",
                        help="allow non-default ports (tests only)")
    parser.add_argument("--memory", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.max_pages < 1 or args.max_depth < 0:
        print("--max-pages must be positive and --max-depth non-negative")
        return 2
    schemes = frozenset({"https", "http"}) if args.allow_http else frozenset({"https"})
    policy = WebPolicy(
        allowed_schemes=schemes,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        same_site_only=not args.no_same_site,
        request_delay_seconds=args.request_delay,
        cache_seconds=args.cache_seconds,
        timeout_seconds=args.timeout,
        max_bytes=args.max_bytes,
        allow_private_hosts=args.allow_private,
        allow_nondefault_ports=args.allow_nondefault_ports)
    memory = MemoryStore(args.memory) if args.memory else None
    try:
        report = WebObserver(policy, memory=memory).observe(args.seed)
    finally:
        if memory is not None:
            memory.close()
    payload = report.to_dict()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"pages: {len(report.pages)}, claims: {len(report.claims)}, "
              f"errors: {len(report.errors)}")
        for page in report.pages:
            print(f"  {page.url} | {page.title[:80]}")
        for error in report.errors:
            print(f"  ERROR {error['url']}: {error['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
