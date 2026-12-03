"""Invariant Causal Prediction (ICP).

A relationship that merely correlates can change when the environment
changes; a causal mechanism should stay stable.  ICP searches for the set of
predictors whose regression coefficients and residual variance are invariant
across environments.  This is NIA's executable answer to "is this causal or
just correlated?".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy import stats


@dataclass
class ICPResult:
    invariant_sets: list[set[str]] = field(default_factory=list)
    estimated_parents: set[str] = field(default_factory=set)
    best_set: set[str] | None = None
    scores: dict[frozenset[str], float] = field(default_factory=dict)
    explanation: str = ""


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    dof = max(len(y) - x.shape[1], 1)
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(x.T @ x)
    se = np.sqrt(np.clip(np.diag(xtx_inv) * sigma2, 0.0, None))
    return coef, resid, se


def _subset_invariant(
    environments: list[dict[str, np.ndarray]],
    target: str,
    subset: set[str],
    alpha: float,
    variance_ratio: float = 25.0,
) -> tuple[bool, float]:
    """Return (invariant, pooled R^2) for one predictor subset."""
    beta_rows: list[np.ndarray] = []
    se_rows: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    for env in environments:
        y = np.asarray(env[target], dtype=float)
        cols = [np.ones_like(y)] + [np.asarray(env[s], dtype=float) for s in sorted(subset)]
        x = np.column_stack(cols)
        coef, resid, se = _ols(x, y)
        beta_rows.append(coef)
        se_rows.append(se)
        residuals.append(resid)
    betas = np.asarray(beta_rows)
    ses = np.asarray(se_rows)

    df = len(environments) - 1
    for j in range(betas.shape[1]):
        w = 1.0 / np.clip(ses[:, j] ** 2, 1e-12, None)
        pooled = float(np.sum(w * betas[:, j]) / np.sum(w))
        q = float(np.sum((betas[:, j] - pooled) ** 2 / np.clip(ses[:, j] ** 2, 1e-12, None)))
        if stats.chi2.sf(q, df) <= alpha:
            return False, 0.0

    # Residual variance must be comparable across environments.  A robust
    # ratio guard is used instead of Bartlett's test, which becomes
    # over-sensitive when variances are near zero (as happens for a
    # multiplicative law observed with additive noise in log space).
    variances = [float(np.var(r)) for r in residuals]
    positive = [v for v in variances if v > 1e-15]
    if len(positive) >= 2 and max(positive) / min(positive) > variance_ratio:
        return False, 0.0

    # pooled R^2 of the subset across all environments
    y_all = np.concatenate([np.asarray(e[target], dtype=float) for e in environments])
    preds = []
    for env, beta in zip(environments, betas):
        y = np.asarray(env[target], dtype=float)
        cols = [np.ones_like(y)] + [np.asarray(env[s], dtype=float) for s in sorted(subset)]
        preds.append(np.column_stack(cols) @ beta)
    pred_all = np.concatenate(preds)
    ss_res = float(np.sum((y_all - pred_all) ** 2))
    ss_tot = float(np.sum((y_all - y_all.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return True, float(r2)


def invariant_causal_prediction(
    environments: list[dict[str, np.ndarray]],
    target: str,
    predictors: list[str] | None = None,
    alpha: float = 0.01,
    min_r2: float = 0.05,
) -> ICPResult:
    """Find all predictor subsets whose conditional model is environment-invariant.

    The estimated causal parents are the intersection of every statistically
    invariant set, which is the ICP identification guarantee.  ``min_r2`` is
    used only to select a *useful* best set, never to hide invariant sets.
    """
    if len(environments) < 2:
        raise ValueError("ICP needs at least two environments")
    if predictors is None:
        predictors = [k for k in environments[0] if k != target]
    all_sets: list[set[str]] = []
    scores: dict[frozenset[str], float] = {}
    for size in range(len(predictors) + 1):
        for combo in combinations(sorted(predictors), size):
            subset = set(combo)
            invariant, r2 = _subset_invariant(environments, target, subset, alpha)
            scores[frozenset(subset)] = r2
            if invariant:
                all_sets.append(subset)

    if not all_sets:
        return ICPResult([], set(), None, scores,
                         "no subset survived the invariance tests; causal parents unidentified")

    intersection = set.intersection(*all_sets) if all_sets else set()
    useful = [s for s in all_sets if scores[frozenset(s)] >= min_r2]
    best = max(useful, key=lambda s: (scores[frozenset(s)], -len(s))) if useful else None
    explanation = (
        f"{len(all_sets)} invariant set(s); intersection={sorted(intersection)}; "
        f"best predictive invariant set={sorted(best) if best else None}"
    )
    return ICPResult(all_sets, intersection, best, scores, explanation)
