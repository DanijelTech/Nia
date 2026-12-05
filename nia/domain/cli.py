"""CLI for persistent domain research sessions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..logging import VerboseJournal
from ..memory import MemoryStore
from ..research import ResearchJournal
from ..web import WebPolicy
from .explorer import DomainExplorer, OpenDomainSession
from .session import DomainStore


def _status(session: Any) -> dict[str, Any]:
    return {
        "session": session.status(),
        "mechanisms": [
            {"id": mechanism.id, "name": mechanism.name,
             "laws": [str(law.expressions) for law in mechanism.laws],
             "predictions": len(mechanism.predictions),
             "evidence": len(mechanism.evidence_ids)}
            for mechanism in session.mechanisms
        ],
        "open_questions": list(session.open_questions),
        "gaps": list(session.gaps),
        "cross_domain_links": list(session.cross_domain_links),
        "metadata": dict(session.metadata),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nia --enter-domain",
        description="Enter or resume a persistent open-domain research session.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--enter-domain", metavar="NAME")
    action.add_argument("--resume-domain", metavar="ID")
    action.add_argument("--domain-status", metavar="ID")
    parser.add_argument("--seed", action="append", default=None,
                        help="seed URL for --enter-domain (repeatable)")
    parser.add_argument("--mode", choices=["domain-only", "general"],
                        default="domain-only")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--cross-site", action="store_true")
    parser.add_argument("--memory", type=Path, default=Path("nia_memory.sqlite"))
    parser.add_argument("--journal", type=Path, default=Path("nia_journal.sqlite"))
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--verbose-log", type=Path, default=Path("nia_domain.log"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.cycles < 0:
        print("--cycles must be non-negative")
        return 2
    memory = MemoryStore(args.memory)
    store = DomainStore(memory)
    journal = ResearchJournal(args.journal)
    verbose = VerboseJournal(args.verbose_log) if args.verbose else None
    try:
        if args.domain_status is not None:
            session = store.load(args.domain_status)
            payload = _status(session)
        elif args.enter_domain is not None:
            if not args.seed:
                print("--enter-domain requires at least one --seed URL")
                return 2
            mode = "domain_only" if args.mode == "domain-only" else "general"
            explorer = DomainExplorer(
                store, WebPolicy(request_delay_seconds=0.5))
            session = explorer.create(args.enter_domain, args.seed, mode)
            explorer.explore(session, max_pages=args.max_pages,
                             max_depth=args.max_depth,
                             cross_site=args.cross_site)
            payload = _status(session)
            if args.continuous:
                payload["run"] = OpenDomainSession(
                    session, store, journal, verbose).run(
                        cycles=args.cycles, max_steps=args.max_steps,
                        max_seconds=args.max_seconds)
                payload = _status(session)
        else:
            session = store.load(args.resume_domain or "")
            payload = _status(session)
            if args.continuous:
                payload["run"] = OpenDomainSession(
                    session, store, journal, verbose).run(
                        cycles=args.cycles, max_steps=args.max_steps,
                        max_seconds=args.max_seconds)
                payload = _status(session)
    finally:
        if verbose is not None:
            verbose.close()
        journal.close()
        memory.close()
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        status = payload["session"]
        print(f"domain: {status['name']} ({status['id']})")
        print(f"  mode: {status['mode']}, mechanisms: {status['mechanisms']} "
              f"(active {status['active_mechanisms']}), "
              f"open questions: {status['open_questions']}, "
              f"gaps: {status['gaps']}")
        for mechanism in payload["mechanisms"]:
            print(f"  - {mechanism['id']}: {mechanism['laws']} "
                  f"predictions={mechanism['predictions']}")
        if "run" in payload:
            print(f"  run: {payload['run']}")
    return 0
