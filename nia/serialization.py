"""Exact, shared serialisation for probability distributions.

Mechanisms and dynamical models both persist parameter distributions.  Keeping
one implementation guarantees that a round-trip preserves the distribution
exactly, including empirical samples, rather than approximating it.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .uncertainty import Distribution, Empirical, Gaussian


def dist_to_dict(dist: Distribution | None) -> dict[str, Any] | None:
    if dist is None:
        return None
    if isinstance(dist, Gaussian):
        return {"type": "gaussian", "mean": dist.mean().tolist(),
                "cov": dist.covariance().tolist()}
    if isinstance(dist, Empirical):
        return {"type": "empirical", "samples": dist.samples().tolist(),
                "weights": dist.weights().tolist()}
    raise TypeError(f"unsupported distribution type {type(dist).__name__}")


def dist_from_dict(d: dict[str, Any] | None) -> Distribution | None:
    if d is None:
        return None
    if d["type"] == "gaussian":
        return Gaussian(np.asarray(d["mean"], dtype=float), np.asarray(d["cov"], dtype=float))
    if d["type"] == "empirical":
        return Empirical(np.asarray(d["samples"], dtype=float),
                         np.asarray(d["weights"], dtype=float))
    raise ValueError(f"unknown distribution type {d['type']!r}")
