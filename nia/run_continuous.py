"""Continuous autonomous research entry point.

``python -m nia --continuous`` delegates here.  The actual source registry,
scheduler and supervisor are built by ``nia.supervise``; this module only
translates the continuous-mode flags and keeps the explicit external-action
approval.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nia --continuous",
        description="Run NIA continuously with verbose research journals.")
    parser.add_argument("--verbose", action="store_true",
                        help="write the human + JSONL research journal")
    parser.add_argument("--verbose-log", type=Path,
                        default=Path("nia_verbose.log"))
    parser.add_argument("--max-log-records", type=int, default=10000,
                        help="in-memory verbose record cap")
    parser.add_argument("--journal", type=Path,
                        default=Path("nia_journal.sqlite"))
    parser.add_argument("--memory", type=Path,
                        default=Path("nia_memory.sqlite"))
    parser.add_argument("--source", action="append",
                        choices=["nasa_power", "open_meteo", "usgs"],
                        help="built-in source (repeatable)")
    parser.add_argument("--source-config", type=Path, action="append",
                        help="JSON source manifest (repeatable)")
    parser.add_argument("--duration", default="7d",
                        help="run length, e.g. 1h, 1d, 7d")
    parser.add_argument("--cycle-seconds", type=float, default=0.0)
    parser.add_argument("--idle-seconds", type=float, default=30.0)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=300.0)
    parser.add_argument("--evidence-max-age", type=float, default=900.0)
    parser.add_argument("--branch-max-steps", type=int, default=100)
    parser.add_argument("--branch-max-seconds", type=float, default=1800.0)
    parser.add_argument("--forget-every", type=int, default=1)
    parser.add_argument("--max-evidence", type=int, default=None)
    parser.add_argument("--working-capacity", type=int, default=None)
    parser.add_argument("--observe-every", type=int, default=0)
    parser.add_argument("--observe-source", action="append", default=None)
    parser.add_argument("--web-seed", action="append", default=None)
    parser.add_argument("--web-observe-every", type=int, default=1)
    parser.add_argument("--web-max-pages", type=int, default=10)
    parser.add_argument("--web-depth", type=int, default=1)
    parser.add_argument("--web-cross-site", action="store_true")
    parser.add_argument("--web-request-delay", type=float, default=1.0)
    parser.add_argument("--max-nodes", type=int, default=5)
    parser.add_argument("--cap", type=int, default=800)
    parser.add_argument("--stop-file", type=Path, default=Path("NIA_STOP"))
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--allow-external", action="store_true",
                        help="explicitly allow remote evidence fetches")
    args = parser.parse_args(argv)

    from .supervise import main as supervise_main

    forwarded = [
        "--duration", str(args.duration),
        "--cycle-seconds", str(args.cycle_seconds),
        "--idle-seconds", str(args.idle_seconds),
        "--max-steps", str(args.max_steps),
        "--max-seconds", str(args.max_seconds),
        "--evidence-max-age", str(args.evidence_max_age),
        "--branch-max-steps", str(args.branch_max_steps),
        "--branch-max-seconds", str(args.branch_max_seconds),
        "--forget-every", str(args.forget_every),
        "--observe-every", str(args.observe_every),
        "--max-nodes", str(args.max_nodes),
        "--cap", str(args.cap),
        "--journal", str(args.journal),
        "--memory", str(args.memory),
        "--stop-file", str(args.stop_file),
        "--clear-stop",
        "--max-log-records", str(args.max_log_records),
        "--web-observe-every", str(args.web_observe_every),
        "--web-max-pages", str(args.web_max_pages),
        "--web-depth", str(args.web_depth),
        "--web-request-delay", str(args.web_request_delay),
    ]
    for seed in args.web_seed or []:
        forwarded += ["--web-seed", seed]
    if args.web_cross_site:
        forwarded.append("--web-cross-site")
    for name in args.source or []:
        forwarded += ["--source", name]
    if args.max_evidence is not None:
        forwarded += ["--max-evidence", str(args.max_evidence)]
    if args.working_capacity is not None:
        forwarded += ["--working-capacity", str(args.working_capacity)]
    for name in args.observe_source or []:
        forwarded += ["--observe-source", name]
    for path in args.source_config or []:
        forwarded += ["--source-config", str(path)]
    if args.log_file is not None:
        forwarded += ["--log-file", str(args.log_file)]
    forwarded += ["--log-level", args.log_level]
    if args.allow_external:
        forwarded.append("--allow-external")
    if args.verbose:
        forwarded += ["--verbose", "--verbose-log", str(args.verbose_log)]
    return supervise_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
