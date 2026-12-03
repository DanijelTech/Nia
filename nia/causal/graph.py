"""Directed acyclic causal graphs, d-separation and adjustment sets.

This module is the structural backbone of NIA's causal reasoning.  It makes
the correlation/causation distinction executable: a graph encodes which
conditional independences are implied by a causal hypothesis, and d-separation
decides whether a proposed adjustment set actually blocks confounding.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any


@dataclass
class CausalGraph:
    """A DAG over named variables."""

    nodes: list[str]
    edges: set[tuple[str, str]] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.nodes = list(dict.fromkeys(self.nodes))
        known = set(self.nodes)
        for a, b in self.edges:
            if a not in known or b not in known:
                raise ValueError(f"edge {(a, b)!r} references unknown node")
            if a == b:
                raise ValueError("self-loops are not allowed")
        if self._has_cycle():
            raise ValueError("causal graph must be acyclic")

    def _has_cycle(self) -> bool:
        state: dict[str, int] = {}

        def visit(n: str) -> bool:
            state[n] = 1
            for c in self.children(n):
                if state.get(c) == 1 or (state.get(c, 0) == 0 and visit(c)):
                    return True
            state[n] = 2
            return False

        return any(state.get(n, 0) == 0 and visit(n) for n in self.nodes)

    def parents(self, n: str) -> set[str]:
        return {a for a, b in self.edges if b == n}

    def children(self, n: str) -> set[str]:
        return {b for a, b in self.edges if a == n}

    def ancestors(self, of: set[str]) -> set[str]:
        """Strict ancestors of ``of``."""
        out: set[str] = set()
        stack = list(of)
        while stack:
            cur = stack.pop()
            for p in self.parents(cur):
                if p not in out:
                    out.add(p)
                    stack.append(p)
        return out

    def descendants(self, of: set[str]) -> set[str]:
        out: set[str] = set()
        stack = list(of)
        while stack:
            cur = stack.pop()
            for c in self.children(cur):
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    def remove_edges(self, edges: set[tuple[str, str]]) -> "CausalGraph":
        return CausalGraph(self.nodes, self.edges - set(edges))

    def remove_out_edges(self, n: str) -> "CausalGraph":
        return CausalGraph(self.nodes, {(a, b) for a, b in self.edges if a != n})

    def remove_in_edges(self, n: str) -> "CausalGraph":
        return CausalGraph(self.nodes, {(a, b) for a, b in self.edges if b != n})

    def d_separated(self, x: str, y: str, z: set[str] | None = None) -> bool:
        """True iff x and y are d-separated by the conditioning set z."""
        z = set(z or set())
        known = set(self.nodes)
        unknown = ({x, y} | z) - known
        if unknown:
            raise KeyError(f"unknown node(s) in d-separation query: {sorted(unknown)}")
        if x == y or x in z or y in z:
            return False
        keep = self.ancestors({x, y} | z) | {x, y} | z
        # moralise the ancestral subgraph
        adj: dict[str, set[str]] = {n: set() for n in keep}
        for n in keep:
            ps = [p for p in self.parents(n) if p in keep]
            for p in ps:
                adj[n].add(p)
                adj[p].add(n)
            for a, b in combinations(ps, 2):
                adj[a].add(b)
                adj[b].add(a)
        # remove conditioned nodes and search for a path
        visited = set(z) | {x}
        stack = [x]
        while stack:
            cur = stack.pop()
            if cur == y:
                return False
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        return True

    def descendants_including(self, of: set[str]) -> set[str]:
        return set(of) | self.descendants(of)

    def is_valid_adjustment(self, cause: str, effect: str, z: set[str]) -> bool:
        """Backdoor criterion: no descendant of cause, and blocks backdoors."""
        if cause in z or effect in z:
            return False
        if z & self.descendants({cause}):
            return False
        return self.remove_out_edges(cause).d_separated(cause, effect, z)

    def backdoor_adjustment_sets(
        self, cause: str, effect: str, max_size: int | None = None
    ) -> list[set[str]]:
        """All valid backdoor adjustment sets, ordered by size then name."""
        candidates = [
            n for n in self.nodes
            if n not in (cause, effect) and n not in self.descendants({cause})
        ]
        limit = len(candidates) if max_size is None else min(max_size, len(candidates))
        found: list[set[str]] = []
        for size in range(0, limit + 1):
            for combo in combinations(sorted(candidates), size):
                z = set(combo)
                if self.is_valid_adjustment(cause, effect, z):
                    found.append(z)
        return found

    def minimal_backdoor_set(self, cause: str, effect: str) -> set[str] | None:
        sets = self.backdoor_adjustment_sets(cause, effect)
        return min(sets, key=lambda s: (len(s), sorted(s))) if sets else None

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": list(self.nodes), "edges": [list(e) for e in sorted(self.edges)]}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "CausalGraph":
        return CausalGraph(list(d["nodes"]), {tuple(e) for e in d["edges"]})


@dataclass
class PDAG:
    """Partially directed graph produced by constraint-based discovery.

    Undirected edges represent Markov-equivalence ambiguity.  NIA does not
    pretend to know a direction it has not identified; callers must either
    intervene or accept the equivalence class.
    """

    nodes: list[str]
    directed: set[tuple[str, str]] = field(default_factory=set)
    undirected: set[frozenset[str]] = field(default_factory=set)

    def adjacent(self, a: str, b: str) -> bool:
        return (a, b) in self.directed or (b, a) in self.directed or frozenset((a, b)) in self.undirected

    def neighbors(self, a: str) -> set[str]:
        out = {b for x, b in self.directed if x == a}
        out |= {x for x, b in self.directed if b == a}
        out |= {next(iter(e - {a})) for e in self.undirected if a in e}
        return out

    def skeleton(self) -> set[frozenset[str]]:
        s = {frozenset(e) for e in self.directed}
        return s | set(self.undirected)
