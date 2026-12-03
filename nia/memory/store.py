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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.evidence import Evidence
from ..core.mechanism import Mechanism
from ..resources import ResourceGovernor

TIER_NAMES = {1: "core", 2: "specialized", 3: "working", 4: "evidence"}
_TOKEN = re.compile(r"[a-zA-Z0-9_]+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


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

    def promote_supported(self, min_evidence: int = 1) -> list[str]:
        """Promote working mechanisms whose evidence count meets a threshold.

        Evidence alone is not support: a refuted prediction, counter-evidence
        or a non-active status keeps the mechanism in working memory.
        """
        promoted = []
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
            if len(payload.get("evidence_ids", [])) >= min_evidence:
                self.promote(item.id, 2)
                promoted.append(item.id)
        return promoted

    def promote_to_core(self, item_id: str, min_salience: float = 2.0) -> MemoryItem:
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
