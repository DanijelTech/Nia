"""Domain explorer and persistent open-domain research session."""
from __future__ import annotations

from typing import Any, Iterable

from ..logging import VerboseJournal
from ..observation.claims import Claim
from ..research.autonomy import ResearchJournal
from ..research.scheduler import ResearchScheduler
from ..web import WebObserver, WebPolicy
from ..web.claims import extract_web_claims
from .experiments import ExperimentProposer
from .inducer import ClaimTableBuilder, MechanismInducer
from .known_laws import KnownLawMatcher
from .session import DomainSession, DomainStore


def _mechanism_key(mechanism: Any) -> tuple[str, ...]:
    if mechanism.laws:
        inputs = tuple(sorted({
            name for law in mechanism.laws for name in law.inputs}))
        outputs = tuple(sorted({
            name for law in mechanism.laws for name in law.outputs}))
        return ("law", *inputs, *outputs)
    return ("qualitative", mechanism.id)


class DomainExplorer:
    def __init__(self, store: DomainStore,
                 policy: WebPolicy | None = None) -> None:
        self.store = store
        self.policy = policy or WebPolicy()
        self.inducer = MechanismInducer(memory=store.memory)
        self.known_laws = KnownLawMatcher(memory=store.memory)
        self.proposer = ExperimentProposer()

    def create(self, name: str, seed_urls: list[str],
               mode: str = "domain_only") -> DomainSession:
        return DomainSession(
            id=self.store.make_id(name), name=name, mode=mode,
            seed_urls=list(seed_urls))

    def _merge_mechanisms(self, groups: list[list[Any]]) -> list[Any]:
        """Merge strategy outputs, preferring known laws, then tables, then claims."""
        merged: list[Any] = []
        seen: set[tuple[str, ...]] = set()
        for group in groups:
            for mechanism in group:
                key = _mechanism_key(mechanism)
                if key in seen:
                    continue
                seen.add(key)
                merged.append(mechanism)
        return merged

    def explore_pages(self, session: DomainSession,
                      pages: Iterable[Any],
                      errors: Iterable[dict[str, Any]] | None = None,
                      claims: Iterable[Claim] | None = None) -> DomainSession:
        """Run the induction strategies on already-observed pages.

        The explorer tries known-law matching, quantitative table induction and
        claim/qualitative induction.  If all three fail it records a
        ``strategy_exhausted`` gap and explicit follow-up queries instead of a
        bare ``no_mechanisms`` message.
        """
        pages = list(pages)
        claims = list(claims) if claims is not None else [
            claim for page in pages for claim in extract_web_claims(page)]
        strategies: list[dict[str, Any]] = []

        known = self.known_laws.match_tables(
            ClaimTableBuilder().from_pages(pages), session.name)
        strategies.append({"strategy": "known_laws",
                           "mechanisms": len(known)})

        tables = self.inducer.induce_tables(pages, session.name)
        strategies.append({"strategy": "numeric_tables",
                           "mechanisms": len(tables)})

        claim_mechanisms = self.inducer.induce_claims(claims, session.name)
        strategies.append({"strategy": "claims_and_qualitative",
                           "mechanisms": len(claim_mechanisms)})

        mechanisms = self._merge_mechanisms(
            [known, tables, claim_mechanisms])
        for mechanism in mechanisms:
            session.add_mechanism(mechanism)
        for error in (errors or []):
            session.gaps.append({
                "kind": "web_error", "target": error.get("url", ""),
                "reason": error.get("error", "web fetch failed")})
        if not mechanisms:
            session.gaps.append({
                "kind": "strategy_exhausted", "target": session.id,
                "reason": (
                    "known laws, numeric tables and claim/qualitative "
                    "induction all produced no valid mechanism"),
                "attempts": strategies,
            })
            session.metadata["next_queries"] = [
                f"{session.name} data",
                f"{session.name} measurements",
                f"{session.name} review",
            ]
        else:
            session.metadata.pop("next_queries", None)
        session.metadata["induction"] = {
            "pages": len(pages),
            "claims": len(claims),
            "strategies": strategies,
            "mechanisms": len(mechanisms),
        }
        proposals = self.proposer.propose(session)
        session.open_questions.extend(
            proposal.to_dict() for proposal in proposals)
        session.metadata["web_pages"] = len(pages)
        session.metadata["web_claims"] = len(claims)
        self.store.save(session)
        return session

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
        session = self.explore_pages(
            session, report.pages, errors=report.errors,
            claims=getattr(report, "claims", None))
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
