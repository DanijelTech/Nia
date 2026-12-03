"""Constraint-based causal discovery (PC algorithm).

Discovery returns a *partially* directed graph.  NIA deliberately refuses to
invent directions that the data cannot identify; undirected edges are the
honest representation of Markov-equivalence ambiguity.  Orientations are
derived only from conditional-independence facts and the Meek rules.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from ..numerics import partial_correlation
from .graph import PDAG


def pc_algorithm(
    data: dict[str, np.ndarray], alpha: float = 0.01, max_cond: int | None = None
) -> PDAG:
    """Run PC on a dict of aligned columns and return a :class:`PDAG`."""
    nodes = list(data)
    matrix = np.column_stack([np.asarray(data[n], dtype=float) for n in nodes])
    idx = {n: i for i, n in enumerate(nodes)}
    adj: dict[str, set[str]] = {n: set(nodes) - {n} for n in nodes}
    sepset: dict[tuple[str, str], set[str]] = {}

    limit = len(nodes) - 2 if max_cond is None else min(max_cond, len(nodes) - 2)
    for level in range(limit + 1):
        for a in sorted(nodes):
            for b in sorted(adj[a]):
                if b not in adj[a] or a > b:
                    continue
                candidates = sorted(adj[a] - {b})
                if len(candidates) < level:
                    continue
                for s in combinations(candidates, level):
                    _, p = partial_correlation(matrix, idx[a], idx[b], [idx[x] for x in s])
                    if p > alpha:
                        adj[a].discard(b)
                        adj[b].discard(a)
                        sepset[(a, b)] = set(s)
                        sepset[(b, a)] = set(s)
                        break

    directed: set[tuple[str, str]] = set()
    undirected: set[frozenset[str]] = {frozenset((a, b))
                                       for a in nodes for b in adj[a] if a < b}

    def orient(a: str, b: str) -> bool:
        e = frozenset((a, b))
        if e not in undirected:
            return False
        if (b, a) in directed:
            return False
        undirected.discard(e)
        directed.add((a, b))
        return True

    # v-structures: a - c - b with a,b non-adjacent and c not in sepset(a,b)
    for c in nodes:
        neigh = sorted(adj[c])
        for a, b in combinations(neigh, 2):
            if b in adj[a]:
                continue
            if c not in sepset.get((a, b), set()):
                orient(a, c)
                orient(b, c)

    # Meek rules R1-R3
    changed = True
    while changed:
        changed = False
        for a, b in list(directed):
            for c in list(adj[b]):
                if c == a or frozenset((b, c)) not in undirected:
                    continue
                if not _adjacent(adj, a, c):  # R1
                    changed |= orient(b, c)
        for a, b in list(directed):
            for c in sorted(adj[b]):
                if (b, c) in directed and frozenset((a, c)) in undirected and not _adjacent(adj, a, c):
                    changed |= orient(a, c)  # R2
        for a in nodes:
            for b in sorted(adj[a]):
                if frozenset((a, b)) not in undirected:
                    continue
                c_list = [c for c in adj[a] if frozenset((a, c)) in undirected and (c, b) in directed]
                d_list = [d for d in adj[a] if frozenset((a, d)) in undirected and (d, b) in directed]
                for c in c_list:
                    for d in d_list:
                        if c != d and not _adjacent(adj, c, d):
                            changed |= orient(a, b)  # R3

    return PDAG(nodes, directed, undirected)


def _adjacent(adj: dict[str, set[str]], a: str, b: str) -> bool:
    return b in adj[a]
