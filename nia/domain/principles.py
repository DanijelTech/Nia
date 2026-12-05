"""Build shared principles across persistent domain sessions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.network import MechanismNetwork
from ..core.unification import SharedPrinciple
from .session import DomainSession


@dataclass
class PrincipleReport:
    principles: list[SharedPrinciple] = field(default_factory=list)
    links: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "principles": [principle.to_dict()
                           for principle in self.principles],
            "links": list(self.links),
        }


class PrincipleBuilder:
    def __init__(self, min_score: float = 0.5) -> None:
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must lie in [0, 1]")
        self.min_score = min_score

    def build(self, sessions: list[DomainSession]) -> PrincipleReport:
        report = PrincipleReport()
        seen_pairs: set[tuple[str, str]] = set()
        for first_index, first in enumerate(sessions):
            for second in sessions[first_index + 1:]:
                for a in first.mechanisms:
                    if a.status != "active":
                        continue
                    for b in second.mechanisms:
                        if b.status != "active" or a.domain == b.domain:
                            continue
                        pair = (min(a.id, b.id), max(a.id, b.id))
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)
                        network = MechanismNetwork()
                        try:
                            network.add(a)
                            network.add(b)
                            shared = network.find_shared_structure(a.id, b.id)
                        except (ValueError, KeyError):
                            continue
                        if shared.score < self.min_score:
                            continue
                        try:
                            principle = network.unify(a.id, b.id)
                        except (ValueError, KeyError):
                            principle = None
                        if principle is None:
                            continue
                        report.principles.append(principle)
                        link = {
                            "principle_id": principle.id,
                            "source_session": first.id,
                            "target_session": second.id,
                            "source_mechanism": a.id,
                            "target_mechanism": b.id,
                            "score": shared.score,
                        }
                        report.links.append(link)
                        first.cross_domain_links.append(link)
                        second.cross_domain_links.append(link)
        return report
