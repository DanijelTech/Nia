"""Detection of competing explanations that the evidence has not resolved."""
from __future__ import annotations

from ..exploration.hypotheses import HypothesisSet


def conflicting_explanations(
    hypothesis_set: "HypothesisSet", x, y, min_posterior: float = 0.1
) -> list[dict]:
    """Return hypotheses whose posterior mass is too high to ignore.

    A single dominant explanation (posterior >= 1 - min_posterior) yields an
    empty list.  Otherwise the caller is told the evidence is ambiguous.
    """
    post = hypothesis_set.posterior(x, y)
    named = [
        {"name": h.name, "posterior": float(p)}
        for h, p in zip(hypothesis_set.hypotheses, post)
        if p >= min_posterior
    ]
    if len(named) <= 1:
        return []
    return sorted(named, key=lambda d: d["posterior"], reverse=True)
