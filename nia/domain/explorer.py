"""Domain explorer and persistent open-domain research session."""
from __future__ import annotations

from typing import Any

from ..logging import VerboseJournal
from ..research.autonomy import ResearchJournal
from ..research.scheduler import ResearchScheduler
from ..web import WebObserver, WebPolicy
from .experiments import ExperimentProposer
from .inducer import MechanismInducer
from .session import DomainSession, DomainStore


class DomainExplorer:
    def __init__(self, store: DomainStore,
                 policy: WebPolicy | None = None) -> None:
        self.store = store
        self.policy = policy or WebPolicy()
        self.inducer = MechanismInducer()
        self.proposer = ExperimentProposer()

    def create(self, name: str, seed_urls: list[str],
               mode: str = "domain_only") -> DomainSession:
        return DomainSession(
            id=self.store.make_id(name), name=name, mode=mode,
            seed_urls=list(seed_urls))

    def explore(self, session: DomainSession, *,
                max_pages: int | None = None,
                max_depth: int | None = None,
                cross_site: bool = False,
                browser_observer: Any | None = None,
                queries: list[str] | None = None) -> DomainSession:
        if browser_observer is not None:
            if session.seed_urls:
                report = browser_observer.observe(
                    session.seed_urls, max_pages=max_pages,
                    max_depth=max_depth)
            else:
                report = browser_observer.observe_domain(
                    session.name, queries)
        else:
            policy = WebPolicy(
                max_pages=max_pages or self.policy.max_pages,
                max_depth=max_depth if max_depth is not None
                else self.policy.max_depth,
                same_site_only=not cross_site,
                max_bytes=self.policy.max_bytes,
                request_delay_seconds=self.policy.request_delay_seconds,
                cache_seconds=self.policy.cache_seconds)
            observer = WebObserver(policy, memory=self.store.memory)
            report = observer.observe(session.seed_urls)
        mechanisms = self.inducer.induce_pages(report.pages, session.name)
        for mechanism in mechanisms:
            session.add_mechanism(mechanism)
        for error in report.errors:
            session.gaps.append({
                "kind": "web_error", "target": error.get("url", ""),
                "reason": error.get("error", "web fetch failed")})
        if not mechanisms:
            session.gaps.append({
                "kind": "no_mechanisms", "target": session.id,
                "reason": "no numeric table produced a valid falsifiable mechanism"})
        proposals = self.proposer.propose(session)
        session.open_questions.extend(
            proposal.to_dict() for proposal in proposals)
        session.metadata["web_pages"] = len(report.pages)
        session.metadata["web_claims"] = len(report.claims)
        session.metadata["web_skipped_cached"] = int(
            getattr(report, "skipped_cached", 0))
        session.metadata["web_queries"] = list(
            getattr(report, "queries", []))
        self.store.save(session)
        return session


class OpenDomainSession:
    def __init__(self, session: DomainSession, store: DomainStore,
                 journal: ResearchJournal,
                 verbose: VerboseJournal | None = None) -> None:
        self.session = session
        self.store = store
        self.journal = journal
        self.verbose = verbose
        self.proposer = ExperimentProposer()

    def run(self, *, cycles: int = 3, max_steps: int = 5,
            max_seconds: float = 60.0) -> dict[str, Any]:
        if cycles < 0:
            raise ValueError("cycles must be non-negative")
        network = self.session.network()
        scheduler = ResearchScheduler(
            network, self.store.memory, None, self.journal,
            max_steps=max_steps, max_seconds=max_seconds)
        completed = blocked = 0
        for cycle in range(cycles):
            result = scheduler.run()
            completed += result.completed
            blocked += result.blocked
            self.session.mechanisms = list(network.all())
            proposals = self.proposer.propose(self.session)
            self.session.open_questions.extend(
                proposal.to_dict() for proposal in proposals)
            try:
                hierarchy = network.build_hierarchy()
                consistency = network.detect_inconsistencies_across_levels()
                hierarchy_payload = {
                    "levels": hierarchy.to_dict(),
                    "consistent": consistency.is_consistent,
                }
            except (ValueError, KeyError) as exc:
                hierarchy_payload = {"error": str(exc)}
            self.session.metadata["last_cycle"] = cycle + 1
            self.session.metadata["last_hierarchy"] = hierarchy_payload
            self.store.save(self.session)
            if self.verbose is not None:
                self.verbose.record(
                    "domain", "cycle", self.session.id,
                    f"cycle {cycle + 1}: {result.completed} completed, "
                    f"{result.blocked} blocked, {len(proposals)} proposal(s)",
                    session=self.session.status(),
                    proposals=[p.to_dict() for p in proposals])
        return {
            "session": self.session.status(),
            "cycles": cycles,
            "completed": completed,
            "blocked": blocked,
            "open_questions": len(self.session.open_questions),
        }
