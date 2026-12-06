"""Four-tier persistent memory.

The tiers mirror the architecture: core principles (1), specialised models
(2), working research memory (3) and the evidence archive (4).  Storage is
SQLite so that provenance and links survive process restarts.  Retrieval is
lexical (IDF-weighted) plus salience and recency; it is deliberately simple
and inspectable rather than an opaque embedding index.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.evidence import Evidence, is_understanding_support_source
from ..core.mechanism import Mechanism
from ..resources import ResourceGovernor

TIER_NAMES = {1: "core", 2: "specialized", 3: "working", 4: "evidence"}
_TOKEN = re.compile(r"[a-zA-Z0-9_]+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


@dataclass(frozen=True)
class ForgettingPolicy:
    """Bounded forgetting: keep key evidence, discard redundant raw records."""

    keep_per_mechanism: int = 1
    min_supported_predictions: int = 1
    max_evidence_items: int | None = None
    vacuum: bool = True

    def __post_init__(self) -> None:
        if self.keep_per_mechanism < 0:
            raise ValueError("keep_per_mechanism must be non-negative")
        if self.min_supported_predictions < 0:
            raise ValueError("min_supported_predictions must be non-negative")
        if self.max_evidence_items is not None and self.max_evidence_items < 0:
            raise ValueError("max_evidence_items must be non-negative")


@dataclass
class ForgettingReport:
    removed: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    summaries: list[str] = field(default_factory=list)
    compacted_mechanisms: list[str] = field(default_factory=list)
    bytes_before: int = 0
    bytes_after: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "removed": list(self.removed),
            "kept": list(self.kept),
            "summaries": list(self.summaries),
            "compacted_mechanisms": list(self.compacted_mechanisms),
            "bytes_before": self.bytes_before,
            "bytes_after": self.bytes_after,
            "bytes_freed": max(0, self.bytes_before - self.bytes_after),
            "notes": list(self.notes),
        }


@dataclass
class MemoryItem:
    id: str
    tier: int
    kind: str
    name: str
    payload: dict[str, Any]
    salience: float
    created: float
    last_access: float
    access_count: int
    provenance: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "tier": self.tier, "tier_name": TIER_NAMES.get(self.tier, "?"),
                "kind": self.kind, "name": self.name, "payload": self.payload,
                "salience": self.salience, "created": self.created,
                "last_access": self.last_access, "access_count": self.access_count,
                "provenance": self.provenance}


class MemoryStore:
    def __init__(self, path: str | Path = ":memory:"):
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS items (
                id TEXT PRIMARY KEY,
                tier INTEGER NOT NULL,
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                payload TEXT NOT NULL,
                salience REAL NOT NULL,
                created REAL NOT NULL,
                last_access REAL NOT NULL,
                access_count INTEGER NOT NULL,
                provenance TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS links (
                src TEXT NOT NULL,
                dst TEXT NOT NULL,
                relation TEXT NOT NULL,
                PRIMARY KEY (src, dst, relation)
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- writes --------------------------------------------------------------
    def put(self, item_id: str, tier: int, kind: str, name: str, payload: dict[str, Any],
            salience: float = 1.0, provenance: str = "") -> MemoryItem:
        if tier not in TIER_NAMES:
            raise ValueError(f"tier must be one of {sorted(TIER_NAMES)}")
        if not 0.0 <= salience:
            raise ValueError("salience must be non-negative")
        now = time.time()
        existing = self._conn.execute(
            "SELECT created FROM items WHERE id = ?", (item_id,)).fetchone()
        created = existing["created"] if existing else now
        self._conn.execute(
            """INSERT INTO items (id, tier, kind, name, payload, salience, created,
                                  last_access, access_count, provenance)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
               ON CONFLICT(id) DO UPDATE SET
                 tier=excluded.tier, kind=excluded.kind, name=excluded.name,
                 payload=excluded.payload, salience=excluded.salience,
                 last_access=excluded.last_access, provenance=excluded.provenance""",
            (item_id, tier, kind, name, json.dumps(payload, sort_keys=True),
             float(salience), created, now, provenance))
        self._conn.commit()
        return self.get(item_id)

    def put_mechanism(self, mechanism: Mechanism, tier: int = 3,
                      salience: float = 1.0, provenance: str = "") -> MemoryItem:
        return self.put(mechanism.id, tier, "mechanism", mechanism.name,
                        mechanism.to_dict(), salience, provenance or mechanism.domain)

    def put_evidence(self, evidence: Evidence, salience: float = 1.0) -> MemoryItem:
        return self.put(evidence.id, 4, "evidence", evidence.id, evidence.to_dict(),
                        salience, evidence.source)

    def remove(self, item_id: str, keep_links: bool = False) -> bool:
        cur = self._conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
        if not keep_links:
            self._conn.execute("DELETE FROM links WHERE src = ? OR dst = ?", (item_id, item_id))
        self._conn.commit()
        return cur.rowcount > 0

    def promote(self, item_id: str, to_tier: int) -> MemoryItem:
        if to_tier not in TIER_NAMES:
            raise ValueError(f"unknown tier {to_tier}")
        cur = self._conn.execute("UPDATE items SET tier = ? WHERE id = ?", (to_tier, item_id))
        self._conn.commit()
        if cur.rowcount == 0:
            raise KeyError(item_id)
        return self.get(item_id)

    # -- reads ---------------------------------------------------------------
    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(id=row["id"], tier=row["tier"], kind=row["kind"],
                          name=row["name"], payload=json.loads(row["payload"]),
                          salience=row["salience"], created=row["created"],
                          last_access=row["last_access"], access_count=row["access_count"],
                          provenance=row["provenance"])

    def get(self, item_id: str) -> MemoryItem:
        row = self._conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(item_id)
        return self._row_to_item(row)

    def get_mechanism(self, item_id: str) -> Mechanism:
        item = self.get(item_id)
        if item.kind != "mechanism":
            raise TypeError(f"{item_id!r} is a {item.kind!r}, not a mechanism")
        return Mechanism.from_dict(item.payload)

    def get_evidence(self, item_id: str) -> Evidence:
        item = self.get(item_id)
        if item.kind != "evidence":
            raise TypeError(f"{item_id!r} is a {item.kind!r}, not evidence")
        return Evidence.from_dict(item.payload)

    def items_in_tier(self, tier: int) -> list[MemoryItem]:
        rows = self._conn.execute("SELECT * FROM items WHERE tier = ? ORDER BY id", (tier,))
        return [self._row_to_item(r) for r in rows]

    def count_by_tier(self) -> dict[int, int]:
        rows = self._conn.execute("SELECT tier, COUNT(*) AS n FROM items GROUP BY tier")
        return {r["tier"]: r["n"] for r in rows}

    def search(self, query: str, tier: int | None = None, limit: int = 10,
               touch: bool = True) -> list[MemoryItem]:
        """IDF-weighted lexical retrieval with salience and recency priors."""
        if tier is None:
            rows = list(self._conn.execute("SELECT * FROM items"))
        else:
            rows = list(self._conn.execute("SELECT * FROM items WHERE tier = ?", (tier,)))
        if not rows:
            return []
        docs = []
        df: dict[str, int] = {}
        for row in rows:
            text = row["name"] + " " + row["payload"]
            toks = _tokens(text)
            docs.append((row, toks))
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        q = _tokens(query)
        n = len(docs)
        now = time.time()
        scored: list[tuple[float, sqlite3.Row]] = []
        for row, toks in docs:
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            score = 0.0
            for t in q:
                if t in counts:
                    idf = math.log((1 + n) / (1 + df[t])) + 1.0
                    score += idf * (1.0 + math.log(counts[t]))
            score /= math.sqrt(len(toks) + 1.0)
            recency = math.exp(-max(now - row["last_access"], 0.0) / (7 * 86400.0))
            score += 0.3 * row["salience"] + 0.1 * recency + 0.05 * math.log1p(row["access_count"])
            scored.append((score, row))
        scored.sort(key=lambda t: t[0], reverse=True)
        chosen = scored[:limit]
        if touch:
            for _, row in chosen:
                self._conn.execute(
                    "UPDATE items SET last_access = ?, access_count = access_count + 1 WHERE id = ?",
                    (now, row["id"]))
            self._conn.commit()
        return [self._row_to_item(r) for _, r in chosen]

    # -- links & provenance --------------------------------------------------
    def link(self, src: str, dst: str, relation: str) -> None:
        if src == dst:
            raise ValueError("cannot link an item to itself")
        self.get(src)
        self.get(dst)
        self._conn.execute("INSERT OR IGNORE INTO links (src, dst, relation) VALUES (?, ?, ?)",
                           (src, dst, relation))
        self._conn.commit()

    def propagate_confidence(self, item_id: str, evidence_id: str, *,
                             supports: bool = True,
                             amount: float = 0.1) -> float:
        """Adjust an item's salience from one evidence record and link it.

        The evidence link records *why* the confidence changed; the salience
        is clamped at zero so a refutation cannot make it negative.  Only a
        mechanism can receive this update, and the evidence must already be
        stored, so the operation is auditable.
        """
        if amount < 0.0:
            raise ValueError("amount must be non-negative")
        item = self.get(item_id)
        evidence = self.get(evidence_id)
        if item.kind != "mechanism":
            raise TypeError(
                f"item {item_id!r} is {item.kind!r}, not a mechanism")
        if evidence.kind != "evidence":
            raise TypeError(
                f"item {evidence_id!r} is {evidence.kind!r}, not evidence")
        delta = amount if supports else -amount
        salience = max(0.0, item.salience + delta)
        self.put(item.id, item.tier, item.kind, item.name, item.payload,
                 salience, item.provenance)
        self.link(evidence_id, item_id,
                  "supports" if supports else "contradicts")
        return salience

    def neighbors(self, item_id: str, relation: str | None = None,
                  direction: str = "out") -> list[str]:
        if direction == "out":
            sql = "SELECT dst AS n FROM links WHERE src = ?"
            args = [item_id]
        else:
            sql = "SELECT src AS n FROM links WHERE dst = ?"
            args = [item_id]
        if relation is not None:
            sql += " AND relation = ?"
            args.append(relation)
        return [r["n"] for r in self._conn.execute(sql, args)]

    def provenance_closure(self, item_id: str) -> set[str]:
        seen: set[str] = set()
        stack = [item_id]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(self.neighbors(cur))
        return seen

    # -- lifecycle policies --------------------------------------------------
    @staticmethod
    def _priority(row: sqlite3.Row, now: float) -> float:
        recency = math.exp(-max(now - row["last_access"], 0.0) / (7 * 86400.0))
        return float(row["salience"] + 0.1 * recency + 0.05 * math.log1p(row["access_count"]))

    def enforce_working_capacity(self, capacity: int = 50, retain: bool = True) -> list[str]:
        """Evict lowest-priority working items; optionally move them to tier 2."""
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        rows = list(self._conn.execute("SELECT * FROM items WHERE tier = 3"))
        if len(rows) <= capacity:
            return []
        now = time.time()
        rows.sort(key=lambda r: self._priority(r, now))
        evicted = rows[: len(rows) - capacity]
        ids = []
        for row in evicted:
            ids.append(row["id"])
            if retain:
                self.promote(row["id"], 2)
            else:
                self.remove(row["id"])
        return ids

    def _evidence_sources(self, evidence_ids: list[str]) -> set[str]:
        sources: set[str] = set()
        for evidence_id in evidence_ids:
            try:
                evidence = self.get_evidence(evidence_id)
            except (KeyError, TypeError):
                continue
            sources.add(evidence.source)
            source = evidence.context.get("source")
            if isinstance(source, str):
                sources.add(source)
            aggregated = evidence.context.get("sources")
            if isinstance(aggregated, (list, tuple, set, frozenset)):
                sources.update(str(item) for item in aggregated)
        return sources

    def _has_understanding_support(self, payload: dict[str, Any]) -> bool:
        if "[compressed]" in str(payload.get("description", "")):
            return True
        sources = self._evidence_sources(list(payload.get("evidence_ids", [])))
        return any(is_understanding_support_source(source)
                   for source in sources)

    def promote_supported(
        self,
        min_evidence: int = 1,
        require_support: bool = True,
        require_understanding: bool = True,
    ) -> list[str]:
        """Promote working mechanisms that pass the understanding gate.

        A refuted prediction, counter-evidence or a non-active status keeps the
        mechanism in working memory.  With ``require_support`` (the default) at
        least one evidence source must be causal, interventional, transfer,
        derivation or compression support.  With ``require_understanding``
        (the default) the full eight-step gate must also return ``understood``;
        a prediction-only mechanism stays in working memory.
        """
        from ..metacognition.understanding_assessment import UnderstandingGate

        promoted = []
        gate = UnderstandingGate(self)
        for item in self.items_in_tier(3):
            if item.kind != "mechanism":
                continue
            payload = item.payload
            if payload.get("status", "active") != "active":
                continue
            if payload.get("counter_evidence"):
                continue
            if any(prediction.get("status") == "refuted"
                   for prediction in payload.get("predictions", [])):
                continue
            if len(payload.get("evidence_ids", [])) < min_evidence:
                continue
            if require_support and not self._has_understanding_support(payload):
                continue
            if require_understanding:
                try:
                    mechanism = Mechanism.from_dict(payload)
                except (KeyError, TypeError, ValueError):
                    continue
                if not gate.assess(mechanism).understood:
                    continue
            self.promote(item.id, 2)
            promoted.append(item.id)
        return promoted

    def promote_to_core(
        self,
        item_id: str,
        min_salience: float = 2.0,
        require_support: bool = True,
        require_understanding: bool = True,
    ) -> MemoryItem:
        item = self.get(item_id)
        if item.kind != "mechanism":
            raise ValueError("only mechanisms can be promoted to core")
        if item.tier != 2:
            raise ValueError("only specialised (tier 2) items can be promoted to core")
        if item.salience < min_salience:
            raise ValueError(f"salience {item.salience:.2f} below core threshold {min_salience:g}")
        if not item.payload.get("evidence_ids"):
            raise ValueError("core promotion requires recorded evidence")
        if item.payload.get("counter_evidence"):
            raise ValueError("core promotion requires no counter-evidence")
        predictions = item.payload.get("predictions", [])
        if not any(prediction.get("status") == "supported"
                   for prediction in predictions):
            raise ValueError("core promotion requires a supported prediction")
        if require_support and not self._has_understanding_support(item.payload):
            raise ValueError(
                "core promotion requires causal, interventional, transfer, "
                "derivation or compression support")
        if require_understanding:
            from ..metacognition.understanding_assessment import (
                UnderstandingGate,
            )

            mechanism = Mechanism.from_dict(item.payload)
            assessment = UnderstandingGate(self).assess(mechanism)
            if not assessment.understood:
                raise ValueError(
                    "core promotion requires the eight-step understanding gate; "
                    f"missing: {', '.join(assessment.missing)}")
        return self.promote(item_id, 1)

    def deduplicate(self, tier: int | None = None) -> list[str]:
        """Remove exact duplicates, keeping the highest-salience copy."""
        sql = "SELECT * FROM items" if tier is None else "SELECT * FROM items WHERE tier = ?"
        rows = list(self._conn.execute(sql, () if tier is None else (tier,)))
        groups: dict[tuple[Any, ...], list[sqlite3.Row]] = {}
        for row in rows:
            key = (row["kind"], row["name"], row["payload"])
            groups.setdefault(key, []).append(row)
        removed = []
        for group in groups.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda r: r["salience"], reverse=True)
            keep = group[0]
            for dup in group[1:]:
                self.link(keep["id"], dup["id"], "supersedes")
                self.remove(dup["id"], keep_links=True)
                removed.append(dup["id"])
        return removed

    def disk_bytes(self) -> int:
        """Approximate on-disk size of the SQLite store in bytes."""
        page_count = self._conn.execute("PRAGMA page_count").fetchone()[0]
        page_size = self._conn.execute("PRAGMA page_size").fetchone()[0]
        return int(page_count) * int(page_size)

    def repoint_links(self, old_id: str, new_id: str) -> int:
        """Move every link touching ``old_id`` to ``new_id`` and return the count."""
        if old_id == new_id:
            return 0
        self.get(old_id)
        self.get(new_id)
        rows = list(self._conn.execute(
            "SELECT src, dst, relation FROM links WHERE src = ? OR dst = ?",
            (old_id, old_id)))
        moved = 0
        for row in rows:
            src = new_id if row["src"] == old_id else row["src"]
            dst = new_id if row["dst"] == old_id else row["dst"]
            if src == dst:
                continue
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO links (src, dst, relation) VALUES (?, ?, ?)",
                (src, dst, row["relation"]))
            moved += int(cursor.rowcount)
        self._conn.execute("DELETE FROM links WHERE src = ? OR dst = ?",
                           (old_id, old_id))
        self._conn.commit()
        return moved

    def compact_storage(self) -> int:
        """Reclaim free pages with VACUUM and return the resulting size."""
        self._conn.commit()
        self._conn.execute("VACUUM")
        self._conn.commit()
        return self.disk_bytes()

    def summarize_and_forget(
        self,
        policy: ForgettingPolicy | None = None,
    ) -> ForgettingReport:
        """Replace redundant raw evidence with bounded summaries.

        A mechanism is compacted only when it is active, has at least the
        required number of supported predictions (or a qualitative structure),
        has no refuted prediction and no counter-evidence.  Key evidence cited by a supported prediction and
        the newest evidence are kept; the rest is replaced by one summary item
        that records the sources, row count and removed ids.  Provenance links
        are re-pointed to the summary, never silently deleted.
        """
        policy = policy or ForgettingPolicy()
        report = ForgettingReport(bytes_before=self.disk_bytes())
        mechanism_items = [item for tier in (1, 2, 3)
                           for item in self.items_in_tier(tier)
                           if item.kind == "mechanism"]
        for item in mechanism_items:
            if item.kind != "mechanism":
                continue
            payload = item.payload
            if payload.get("status", "active") != "active":
                continue
            if payload.get("counter_evidence"):
                continue
            predictions = payload.get("predictions", [])
            supported = [prediction for prediction in predictions
                         if prediction.get("status") == "supported"]
            if any(prediction.get("status") == "refuted"
                   for prediction in predictions):
                continue
            qualitative_support = bool(payload.get("qualitative_relations"))
            if (len(supported) < policy.min_supported_predictions
                    and not qualitative_support):
                continue
            evidence_ids = [str(evidence_id)
                            for evidence_id in payload.get("evidence_ids", [])]
            if len(evidence_ids) <= policy.keep_per_mechanism:
                report.kept.extend(evidence_ids)
                continue
            cited: list[str] = []
            for prediction in supported:
                for evidence_id in prediction.get("supporting_evidence", []):
                    if evidence_id in evidence_ids and evidence_id not in cited:
                        cited.append(evidence_id)
            existing = []
            for evidence_id in evidence_ids:
                try:
                    existing.append(self.get(evidence_id))
                except KeyError:
                    continue
            keep_ids: list[str] = []
            for evidence_id in cited[:policy.keep_per_mechanism]:
                keep_ids.append(evidence_id)
            for evidence_item in sorted(existing, key=lambda entry: entry.created,
                                        reverse=True):
                if len(keep_ids) >= policy.keep_per_mechanism:
                    break
                if evidence_item.id not in keep_ids:
                    keep_ids.append(evidence_item.id)
            remove_ids = [evidence_id for evidence_id in evidence_ids
                          if evidence_id not in keep_ids]
            if not remove_ids:
                report.kept.extend(keep_ids)
                continue
            sources: set[str] = set()
            total_rows = 0
            for evidence_item in existing:
                if evidence_item.id not in remove_ids:
                    continue
                source = evidence_item.payload.get("context", {}).get("source")
                if isinstance(source, str):
                    sources.add(source)
                aggregated = evidence_item.payload.get("context", {}).get("sources")
                if isinstance(aggregated, (list, tuple, set, frozenset)):
                    sources.update(str(value) for value in aggregated)
                total_rows += int(evidence_item.payload.get("context", {}).get(
                    "n_rows", len(next(iter(evidence_item.payload.get("data", {}).values()), []))))
            summary_id = f"summary_{item.id}"
            summary = Evidence(
                id=summary_id, source="memory_compaction",
                description=f"bounded summary of {len(remove_ids)} evidence item(s) "
                            f"for {item.id}",
                data={},
                context={
                    "mechanism": item.id,
                    "sources": sorted(sources),
                    "n_rows": total_rows,
                    "removed": list(remove_ids),
                    "kept": list(keep_ids),
                })
            self.put_evidence(summary)
            for evidence_id in remove_ids:
                self.repoint_links(evidence_id, summary_id)
                self.remove(evidence_id, keep_links=True)
                report.removed.append(evidence_id)
            for prediction in predictions:
                supporting = prediction.get("supporting_evidence", [])
                prediction["supporting_evidence"] = [
                    summary_id if evidence_id in remove_ids else evidence_id
                    for evidence_id in supporting]
            payload["evidence_ids"] = [*keep_ids, summary_id]
            self.put(item.id, item.tier, item.kind, item.name, payload,
                     item.salience, item.provenance)
            report.summaries.append(summary_id)
            report.kept.extend(keep_ids)
            report.compacted_mechanisms.append(item.id)

        if policy.max_evidence_items is not None:
            evidence_items = self.items_in_tier(4)
            if len(evidence_items) > policy.max_evidence_items:
                referenced: set[str] = set()
                for tier in (1, 2, 3):
                    for item in self.items_in_tier(tier):
                        if item.kind == "mechanism":
                            referenced.update(
                                str(value)
                                for value in item.payload.get("evidence_ids", []))
                candidates = [item for item in evidence_items
                              if item.id not in referenced
                              and not item.id.startswith("summary_")]
                candidates.sort(key=lambda entry: entry.created)
                overflow = len(evidence_items) - policy.max_evidence_items
                for candidate in candidates[:overflow]:
                    self.remove(candidate.id)
                    report.removed.append(candidate.id)
                if overflow > len(candidates):
                    report.notes.append(
                        "global evidence cap could not be reached without "
                        "removing evidence referenced by a mechanism")

        report.bytes_after = (self.compact_storage() if policy.vacuum
                              else self.disk_bytes())
        return report

    def enforce_budget(self, governor: ResourceGovernor) -> int:
        """Raise if the store exceeds the governor's disk budget."""
        size = self.disk_bytes()
        governor.check(disk_bytes=size)
        return size

    def stats(self) -> dict[str, Any]:
        total = self._conn.execute("SELECT COUNT(*) AS n FROM items").fetchone()["n"]
        links = self._conn.execute("SELECT COUNT(*) AS n FROM links").fetchone()["n"]
        return {"total_items": total, "links": links,
                "by_tier": {TIER_NAMES[t]: n for t, n in self.count_by_tier().items()}}

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None, tb: Any) -> None:
        self.close()
