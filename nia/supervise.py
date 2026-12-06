"""Command-line long-running supervisor for allowlisted remote research.

Example (7 days, hourly cycles, explicit external approval):

    python -m nia.supervise --allow-external --days 7

The supervisor bootstraps one mechanism per source, then runs scheduler
cycles.  Each cycle refreshes remote snapshots; when evidence becomes stale the
deterministic agenda asks for it and the resolver selects the matching source.
A stop file (``NIA_STOP`` by default) ends the run cleanly.
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import signal
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .core.network import MechanismNetwork
from .logging import VerboseJournal
from .memory import ForgettingPolicy, MemoryStore
from .observation import ObservationPipeline
from .resources import BranchLimit, ResourceGovernor
from .data import (
    RemoteSource,
    SourceRegistry,
    bootstrap_from_source,
    bootstrap_targets_from_source,
    load_source_manifest,
    nasa_power_daily_source,
    open_meteo_archive_source,
    retarget_sources,
    transfer_error,
    usgs_water_source,
)
from .research import (
    DenyExternalActions, FileStopSwitch, ResearchJournal, ResearchScheduler,
    load_network_from_memory,
)
from .research.agenda import ResearchQuestion
from .research.continuous import ContinuousResearcher
from .research.remote import RemoteSourceResolver

logger = logging.getLogger("nia.supervise")


def _configure_logging(log_file: Path | None, level: str,
                       max_bytes: int, backups: int) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.handlers.RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backups,
            encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True)


def _stop_file_guard(path: Path, clear: bool) -> bool:
    """Refuse to start when a stop file is present, unless asked to clear it."""
    if not path.exists():
        return True
    if clear:
        path.unlink()
        logger.info("removed existing stop file %s", path)
        return True
    logger.error(
        "stop file %s exists; remove it before starting or pass --clear-stop",
        path)
    return False


def parse_duration(value: str) -> float:
    """Parse ``30m``, ``1h``, ``6h``, ``1d`` or ``7d`` into seconds."""
    text = value.strip().lower()
    if not text:
        raise ValueError("duration must not be empty")
    unit = text[-1]
    factors = {"m": 60.0, "h": 3600.0, "d": 86400.0}
    if unit not in factors:
        raise ValueError(f"duration unit must be m, h or d, got {value!r}")
    try:
        amount = float(text[:-1])
    except ValueError as exc:
        raise ValueError(f"invalid duration {value!r}") from exc
    if amount <= 0.0:
        raise ValueError("duration must be positive")
    return amount * factors[unit]


def _build_sources(names: list[str], latitude: float, longitude: float,
                   window_days: int) -> list[RemoteSource]:
    today = datetime.now(timezone.utc).date()
    end = today - timedelta(days=7)
    start = end - timedelta(days=window_days)
    sources: list[RemoteSource] = []
    for name in names:
        if name == "nasa_power":
            sources.append(nasa_power_daily_source(
                latitude, longitude,
                start.strftime("%Y%m%d"), end.strftime("%Y%m%d"),
                parameters=(
                    "T2M", "T2M_MAX", "T2M_MIN", "T2MDEW", "T2MWET",
                    "RH2M", "QV2M", "PS", "WS2M", "WS10M", "WS50M",
                    "PRECTOTCORR"),
                target="T2M"))
        elif name == "open_meteo":
            sources.append(open_meteo_archive_source(
                latitude, longitude, start.isoformat(), end.isoformat(),
                hourly=(
                    "temperature_2m", "relative_humidity_2m",
                    "dew_point_2m", "apparent_temperature",
                    "precipitation", "rain", "snowfall", "cloud_cover",
                    "pressure_msl",
                    "wind_speed_10m", "wind_speed_100m", "wind_gusts_10m",
                    "shortwave_radiation", "direct_radiation",
                    "diffuse_radiation", "et0_fao_evapotranspiration",
                    "soil_temperature_0_to_7cm",
                    "soil_moisture_0_to_7cm"),
                target="T2M"))
        elif name == "usgs":
            sources.append(usgs_water_source())
        else:
            raise SystemExit(f"unknown source {name!r}")
    return sources


def _log_bootstrap(source_name: str, boot: Any) -> None:
    target = None
    for step in boot.steps:
        if step.name == "observe":
            target = step.details.get("target")
    label = f"{source_name} [target={target}]" if target else source_name
    logger.info("bootstrap %s: %d step(s)", label, len(boot.steps))
    dropped = 0
    for step in boot.steps:
        logger.info("  bootstrap %s / %s: %s",
                    label, step.name, step.summary)
        if step.name == "observe":
            dropped = int(
                step.details.get("metadata", {}).get("dropped_rows", 0))
            provenance = step.details.get("provenance", "")
            if provenance:
                logger.info("  snapshot: %s", provenance)
    if boot.mechanism is not None:
        logger.info("  mechanism: %s", boot.mechanism.description)
    if boot.falsification:
        logger.info(
            "  falsification: passed=%s max_relative_error=%s",
            boot.falsification.get("passed"),
            boot.falsification.get("max_relative_error"))
    if boot.calibration:
        logger.info("  calibration: ece=%s", boot.calibration.get("ece"))
    if boot.conformal:
        logger.info("  conformal: coverage=%s",
                    boot.conformal.get("empirical_coverage"))
    if boot.conflicts:
        logger.info("  conflicts: %d", len(boot.conflicts))
    if boot.metacognition:
        logger.info("  metacognition: %s",
                    boot.metacognition.get("status_counts"))
    logger.info(
        "bootstrapped %s%s", label,
        (f" (dropped {dropped} rows with missing values)"
         if dropped else ""))


def _crosscheck(registry: SourceRegistry,
                results: dict[str, list[Any]]) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    cache: dict[str, Any] = {}
    names = registry.names()
    for left_name in names:
        for left_result in results.get(left_name, []):
            mechanism = left_result.mechanism
            if mechanism is None:
                continue
            outputs = {name for law in mechanism.laws
                       for name in law.outputs}
            inputs = {name for law in mechanism.laws
                      for name in law.inputs}
            if len(outputs) != 1:
                continue
            target = next(iter(outputs))
            for right_name in names:
                if right_name == left_name:
                    continue
                right = registry.source(right_name)
                if right.schema.target != target:
                    continue
                if not inputs <= set(right.schema.inputs()):
                    continue
                try:
                    if right_name not in cache:
                        cache[right_name] = registry.fetch(right_name).dataset
                    report = transfer_error(mechanism, cache[right_name])
                except Exception as exc:
                    reports.append({
                        "from": left_name, "to": right_name,
                        "mechanism": mechanism.id,
                        "error": f"{type(exc).__name__}: {exc}"})
                    continue
                reports.append({
                    "from": left_name, "to": right_name,
                    "mechanism": mechanism.id, **report})
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nia.supervise",
        description="Run allowlisted remote research for a bounded period.")
    parser.add_argument("--source", action="append", dest="sources",
                        choices=["nasa_power", "open_meteo", "usgs"],
                        help="built-in source to register (repeatable)")
    parser.add_argument("--source-config", action="append", type=Path,
                        help="JSON manifest of additional structured sources")
    parser.add_argument("--single-target", action="store_true",
                        help="bootstrap only each source's declared target")
    duration_group = parser.add_mutually_exclusive_group()
    duration_group.add_argument(
        "--duration", help="run length, e.g. 1h, 6h, 1d, 7d")
    duration_group.add_argument(
        "--days", type=float, help="run length in days (legacy)")
    parser.add_argument("--cycle-seconds", type=float, default=0.0)
    parser.add_argument("--idle-seconds", type=float, default=30.0,
                        help="pause when the queue is empty")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=300.0)
    parser.add_argument("--branch-max-steps", type=int, default=100,
                        help="per-mechanism step ceiling before effort is reallocated")
    parser.add_argument("--branch-max-seconds", type=float, default=1800.0,
                        help="per-mechanism time ceiling in seconds")
    parser.add_argument("--forget-every", type=int, default=1,
                        help="cycles between bounded-forgetting passes (0 disables)")
    parser.add_argument("--max-evidence", type=int, default=None,
                        help="optional global cap on archived evidence items")
    parser.add_argument("--working-capacity", type=int, default=None,
                        help="optional tier-3 capacity before eviction")
    parser.add_argument("--observe-every", type=int, default=0,
                        help="cycles between bounded observation passes (0 disables)")
    parser.add_argument("--observe-source", action="append", default=None,
                        help="source name to observe (repeatable; default: bootstrapped sources)")
    parser.add_argument("--web-seed", action="append", default=None,
                        help="open-web seed URL (repeatable)")
    parser.add_argument("--web-observe-every", type=int, default=1,
                        help="cycles between open-web observation passes")
    parser.add_argument("--web-max-pages", type=int, default=10)
    parser.add_argument("--web-depth", type=int, default=1)
    parser.add_argument("--web-cross-site", action="store_true",
                        help="follow links across sites")
    parser.add_argument("--web-request-delay", type=float, default=1.0)
    parser.add_argument("--evidence-max-age", type=float, default=900.0)
    parser.add_argument("--max-nodes", type=int, default=3)
    parser.add_argument("--cap", type=int, default=400)
    parser.add_argument("--window-days", type=int, default=30)
    parser.add_argument("--latitude", type=float, default=52.52)
    parser.add_argument("--longitude", type=float, default=13.4)
    parser.add_argument("--journal", type=Path, default=Path("nia_journal.sqlite"))
    parser.add_argument("--memory", type=Path, default=Path("nia_memory.sqlite"))
    parser.add_argument("--stop-file", type=Path, default=Path("NIA_STOP"))
    parser.add_argument("--clear-stop", action="store_true",
                        help="remove an existing stop file before starting")
    parser.add_argument("--log-file", type=Path, default=None,
                        help="optional rotating log file")
    parser.add_argument("--verbose", action="store_true",
                        help="write the human + JSONL research journal")
    parser.add_argument("--verbose-log", type=Path,
                        default=Path("nia_verbose.log"))
    parser.add_argument("--max-log-records", type=int, default=10000,
                        help="in-memory verbose record cap (default 10000)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-max-bytes", type=int, default=10 * 1024 * 1024)
    parser.add_argument("--log-backups", type=int, default=5)
    parser.add_argument("--allow-external", action="store_true",
                        help="explicitly allow remote evidence fetches")
    parser.add_argument("--no-bootstrap", action="store_true",
                        help="load mechanisms from memory instead of fetching")
    parser.add_argument("--crosscheck", action="store_true",
                        help="measure cross-source transfer after bootstrap")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    _configure_logging(
        args.log_file, args.log_level, args.log_max_bytes, args.log_backups)

    if not args.allow_external:
        logger.error("refusing to fetch remote sources without --allow-external")
        return 2
    if not _stop_file_guard(args.stop_file, args.clear_stop):
        return 2
    if args.duration is not None:
        try:
            duration_seconds = parse_duration(args.duration)
        except ValueError as exc:
            logger.error("%s", exc)
            return 2
    elif args.days is not None:
        if args.days <= 0.0:
            logger.error("--days must be positive")
            return 2
        duration_seconds = args.days * 86400.0
    else:
        duration_seconds = 7 * 86400.0
    if args.cycle_seconds < 0.0:
        logger.error("--cycle-seconds must be non-negative")
        return 2
    if args.idle_seconds < 0.0:
        logger.error("--idle-seconds must be non-negative")
        return 2
    if args.max_nodes < 1 or args.cap < 1:
        logger.error("--max-nodes and --cap must be positive")
        return 2
    if args.branch_max_steps < 0:
        logger.error("--branch-max-steps must be non-negative")
        return 2
    if args.branch_max_seconds <= 0.0:
        logger.error("--branch-max-seconds must be positive")
        return 2
    if args.forget_every < 0:
        logger.error("--forget-every must be non-negative")
        return 2
    if args.max_evidence is not None and args.max_evidence < 0:
        logger.error("--max-evidence must be non-negative")
        return 2
    if args.working_capacity is not None and args.working_capacity < 0:
        logger.error("--working-capacity must be non-negative")
        return 2
    if args.observe_every < 0:
        logger.error("--observe-every must be non-negative")
        return 2

    manifest_sources: list[RemoteSource] = []
    for path in args.source_config or []:
        manifest_sources.extend(load_source_manifest(path))
    if args.sources is None and manifest_sources:
        sources = manifest_sources
    else:
        names = args.sources or ["nasa_power", "open_meteo", "usgs"]
        sources = _build_sources(
            names, args.latitude, args.longitude, args.window_days)
        sources.extend(manifest_sources)
    if args.single_target:
        registry_sources = list(sources)
    else:
        registry_sources = list(sources)
        for source in sources:
            registry_sources.extend(retarget_sources(source, None))
    registry = SourceRegistry(registry_sources)
    memory = MemoryStore(args.memory)
    journal = ResearchJournal(args.journal)
    results: dict[str, list[Any]] = {}

    if args.no_bootstrap:
        network = load_network_from_memory(memory)
        if len(network) == 0:
            print("no mechanisms in memory; run without --no-bootstrap first",
                  file=sys.stderr)
            return 1
    else:
        network = MechanismNetwork()
        for source in sources:
            # USGS discharge/gage height is a deterministic rating curve;
            # its near-perfect correlation is expected, so only the
            # correlation guard is relaxed for this source.  Name-based and
            # temporal leakage checks remain active.
            threshold = (0.9999 if source.name == "usgs_water" else 0.999)
            if args.single_target:
                try:
                    boot = bootstrap_from_source(
                        registry, source.name, network, memory,
                        rng=np.random.default_rng(0),
                        max_nodes=args.max_nodes, cap=args.cap,
                        correlation_threshold=threshold)
                    results[source.name] = [boot]
                    _log_bootstrap(source.name, boot)
                except Exception as exc:
                    logger.error("bootstrap %s failed: %s: %s",
                                 source.name, type(exc).__name__, exc)
                continue
            try:
                boots, errors = bootstrap_targets_from_source(
                    registry, source.name, network, memory,
                    rng=np.random.default_rng(0),
                    max_nodes=args.max_nodes, cap=args.cap,
                    correlation_threshold=threshold)
                results[source.name] = boots
                for boot in boots:
                    _log_bootstrap(source.name, boot)
                for error in errors:
                    logger.error("bootstrap %s failed: %s",
                                 error["source"], error["error"])
            except Exception as exc:
                logger.error("bootstrap %s failed: %s: %s",
                             source.name, type(exc).__name__, exc)
        if len(network) == 0:
            print("no mechanisms bootstrapped; aborting", file=sys.stderr)
            return 1

    crosscheck = _crosscheck(registry, results) if args.crosscheck else []
    resolver = RemoteSourceResolver(registry)
    observation_pipeline = ObservationPipeline(
        network, memory, rng=np.random.default_rng(0),
        max_nodes=args.max_nodes, cap=args.cap)
    observation_names = args.observe_source or [source.name for source in sources]
    for observation_name in observation_names:
        try:
            registry.source(observation_name)
        except KeyError:
            logger.error("unknown observation source %s", observation_name)
            return 2

    def observe() -> Any:
        return observation_pipeline.observe_registry(registry, observation_names)

    web_observer = None
    if args.web_seed:
        if not args.allow_external:
            logger.error("--web-seed requires explicit --allow-external")
            return 2
        if args.web_observe_every < 1:
            logger.error("--web-observe-every must be positive")
            return 2
        from .web import WebObserver, WebPolicy
        web_observer = WebObserver(
            WebPolicy(
                max_pages=args.web_max_pages,
                max_depth=args.web_depth,
                same_site_only=not args.web_cross_site,
                request_delay_seconds=args.web_request_delay),
            memory=memory)
        logger.info("open web seeds: %s", ", ".join(args.web_seed))

    def observe_web() -> Any:
        assert web_observer is not None
        return web_observer.observe(args.web_seed or [])

    governor = ResourceGovernor(branch_limit=BranchLimit(
        max_steps=args.branch_max_steps,
        max_seconds=args.branch_max_seconds))
    scheduler = ResearchScheduler(
        network, memory, None, journal,
        governor=governor,
        approval=DenyExternalActions(allow_external=True),
        resolver=resolver,
        max_steps=args.max_steps,
        max_seconds=args.max_seconds,
        evidence_max_age_seconds=args.evidence_max_age,
        rng=np.random.default_rng(0))
    stop_event = threading.Event()

    def _handle_signal(signum: int, frame: Any) -> None:
        stop_event.set()
        logger.info(
            "received signal %s; stopping after the current cycle", signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, _handle_signal)

    rotation = 0

    def aggressive_falsification() -> dict[str, Any] | None:
        nonlocal rotation
        active = sorted(
            (mechanism for mechanism in network.active()
             if mechanism.predictions),
            key=lambda item: item.id)
        if not active:
            return None
        # Round-robin instead of always choosing the most-evidenced mechanism.
        # The latter is a positive-feedback loop: each falsification adds
        # evidence, so the same mechanism is selected forever.
        mechanism = active[rotation % len(active)]
        rotation += 1
        question = ResearchQuestion(
            "falsify_aggressively", mechanism.id, 0.9,
            "per-cycle aggressive falsification (round-robin over active "
            "mechanisms with predictions)",
            {})
        adapter = scheduler.executor.adapter_for(question)
        if adapter is None:
            return {"status": "blocked",
                    "summary": "no observation adapter is available",
                    "question": question.to_dict()}
        scheduler.executor.adapter = adapter
        return scheduler.executor.execute(question).to_dict()

    stop_file = FileStopSwitch(args.stop_file)
    if args.max_log_records < 1:
        logger.error("--max-log-records must be positive")
        return 2
    verbose = (VerboseJournal(args.verbose_log,
                              max_records=args.max_log_records)
               if args.verbose
               else VerboseJournal(None, max_records=args.max_log_records))
    researcher = ContinuousResearcher(
        scheduler, journal, verbose,
        governor=scheduler.governor,
        stop_requested=lambda: stop_event.is_set() or stop_file(),
        refresher=resolver.refresh_all,
        cycle_seconds=args.cycle_seconds,
        idle_seconds=args.idle_seconds,
        max_seconds=duration_seconds,
        max_steps_per_cycle=args.max_steps,
        max_seconds_per_cycle=args.max_seconds,
        forget_every_cycles=args.forget_every,
        forgetting_policy=ForgettingPolicy(
            max_evidence_items=args.max_evidence),
        working_capacity=args.working_capacity,
        observation=observe if args.observe_every > 0 else None,
        observe_every_cycles=args.observe_every,
        web_observation=observe_web if web_observer is not None else None,
        web_observe_every_cycles=args.web_observe_every if web_observer else 0,
        aggressive_falsification=aggressive_falsification,
    )
    logger.info("run duration: %.1f seconds", duration_seconds)
    report = researcher.run()
    verbose.close()

    payload = {
        "duration_seconds": duration_seconds,
        "sources": registry.describe(),
        "crosscheck": crosscheck,
        "supervisor": report.supervisor,
        "understanding": report.understanding,
        "observation_findings": report.observation_findings,
        "web_pages": report.web_pages,
        "web_claims": report.web_claims,
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(f"cycles: {report.cycles}")
        print(f"completed: {report.completed}, blocked: {report.blocked}, "
              f"needs_review: {report.needs_review}, "
              f"cancelled: {report.cancelled}, errors: {report.errors}")
        print(f"uptime: {report.uptime_seconds / 3600.0:.2f} h, "
              f"MTTR: {report.mttr_seconds}, "
              f"stopped: {report.stopped_because}")
        for entry in crosscheck:
            if "normalized_rmse" in entry:
                print(f"crosscheck {entry['from']} -> {entry['to']}: "
                      f"error {entry['normalized_rmse']:.4g} "
                      f"(baseline {entry['baseline_normalized_rmse']:.4g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
