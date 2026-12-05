"""Persistent domain research sessions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..core.mechanism import Mechanism
from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class DomainSession:
    id: str
    name: str
    mode: str
    seed_urls: list[str] = field(default_factory=list)
    mechanisms: list[Mechanism] = field(default_factory=list)
    open_questions: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[dict[str, Any]] = field(default_factory=list)
    cross_domain_links: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    VALID_MODES = frozenset({"domain_only", "general"})

    def __post_init__(self) -> None:
        if not self.id or not self.name:
            raise ValueError("domain session needs id and name")
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"unknown domain mode {self.mode!r}")

    def network(self) -> MechanismNetwork:
        network = MechanismNetwork()
        for mechanism in self.mechanisms:
            try:
                network.add(mechanism)
            except ValueError:
                network.replace(mechanism.id, mechanism,
                                reason="restored domain session")
        return network

    def add_mechanism(self, mechanism: Mechanism) -> None:
        for index, existing in enumerate(self.mechanisms):
            if existing.id == mechanism.id:
                self.mechanisms[index] = mechanism
                break
        else:
            self.mechanisms.append(mechanism)
        self.updated_at = _now()

    def status(self) -> dict[str, Any]:
        active = [m for m in self.mechanisms if m.status == "active"]
        prediction_only = sum(
            1 for m in active
            if m.predictions and not m.causal_edges)
        return {
            "id": self.id,
            "name": self.name,
            "mode": self.mode,
            "seed_urls": list(self.seed_urls),
            "mechanisms": len(self.mechanisms),
            "active_mechanisms": len(active),
            "prediction_only": prediction_only,
            "open_questions": len(self.open_questions),
            "gaps": len(self.gaps),
            "cross_domain_links": len(self.cross_domain_links),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "mode": self.mode,
            "seed_urls": list(self.seed_urls),
            "mechanisms": [m.to_dict() for m in self.mechanisms],
            "open_questions": list(self.open_questions),
            "gaps": list(self.gaps),
            "cross_domain_links": list(self.cross_domain_links),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_dict(payload: dict[str, Any]) -> "DomainSession":
        return DomainSession(
            id=str(payload["id"]), name=str(payload["name"]),
            mode=str(payload["mode"]),
            seed_urls=[str(u) for u in payload.get("seed_urls", [])],
            mechanisms=[Mechanism.from_dict(m)
                        for m in payload.get("mechanisms", [])],
            open_questions=list(payload.get("open_questions", [])),
            gaps=list(payload.get("gaps", [])),
            cross_domain_links=list(payload.get("cross_domain_links", [])),
            created_at=str(payload.get("created_at", _now())),
            updated_at=str(payload.get("updated_at", _now())),
            metadata=dict(payload.get("metadata", {})))


class DomainStore:
    def __init__(self, memory: MemoryStore) -> None:
        self.memory = memory

    @staticmethod
    def make_id(name: str) -> str:
        safe = "".join(ch if ch.isalnum() else "_" for ch in name.lower())
        safe = "_".join(part for part in safe.split("_") if part)
        return f"{safe or 'domain'}_{datetime.now(timezone.utc).date().isoformat()}"

    def save(self, session: DomainSession) -> str:
        session.updated_at = _now()
        key = f"domain_session:{session.id}"
        self.memory.put(key, 2, "domain_session", session.name,
                        session.to_dict(), provenance=f"domain:{session.id}")
        return key

    def load(self, session_id: str) -> DomainSession:
        item = self.memory.get(f"domain_session:{session_id}")
        if item.kind != "domain_session":
            raise ValueError(f"{session_id!r} is not a domain session")
        return DomainSession.from_dict(item.payload)

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            {"id": item.name, "name": item.payload.get("name", item.name),
             "updated_at": item.payload.get("updated_at", "")}
            for item in self.memory.items_in_tier(2)
            if item.kind == "domain_session"
        ]
