"""Structural Causal Models with exact interventional and counterfactual math.

The linear-Gaussian SCM is used because it admits *exact* do-calculus and
counterfactual inference (abduction -> action -> prediction) with closed-form
linear algebra.  That makes NIA's causal claims auditable rather than
approximate.  Nonlinear mechanisms are represented elsewhere as laws; this
layer owns the causal structure and its identification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..numerics import safe_solve
from ..uncertainty import Gaussian
from .graph import CausalGraph


@dataclass
class LinearGaussianSCM:
    graph: CausalGraph
    weights: dict[tuple[str, str], float] = field(default_factory=dict)
    noise_sd: dict[str, float] = field(default_factory=dict)
    intercepts: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for a, b in self.graph.edges:
            if (a, b) not in self.weights:
                raise ValueError(f"missing weight for edge {(a, b)!r}")
        for edge in self.weights:
            if edge not in self.graph.edges:
                raise ValueError(f"weight supplied for non-edge {edge!r}")
        for n in self.graph.nodes:
            if n not in self.noise_sd:
                raise ValueError(f"missing noise_sd for node {n!r}")
            self.intercepts.setdefault(n, 0.0)
        for n in self.noise_sd:
            if n not in self.graph.nodes:
                raise ValueError(f"noise_sd supplied for unknown node {n!r}")
        for n in self.intercepts:
            if n not in self.graph.nodes:
                raise ValueError(f"intercept supplied for unknown node {n!r}")

    # -- linear algebra ------------------------------------------------------
    def topological_order(self) -> list[str]:
        indeg = {n: len(self.graph.parents(n)) for n in self.graph.nodes}
        queue = [n for n in self.graph.nodes if indeg[n] == 0]
        order: list[str] = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for c in sorted(self.graph.children(cur)):
                indeg[c] -= 1
                if indeg[c] == 0:
                    queue.append(c)
        if len(order) != len(self.graph.nodes):
            raise ValueError("graph is cyclic")
        return order

    def _index(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.graph.nodes)}

    def coefficient_matrix(self) -> np.ndarray:
        """B with X = B X + U + c, i.e. B[i, j] is the weight of j -> i."""
        idx = self._index()
        b = np.zeros((len(idx), len(idx)))
        for (a, c), w in self.weights.items():
            b[idx[c], idx[a]] = w
        return b

    def structural_matrix(self) -> np.ndarray:
        """A = (I - B)^-1, so X = A (U + c)."""
        b = self.coefficient_matrix()
        return safe_solve(np.eye(b.shape[0]) - b, np.eye(b.shape[0]))

    def intercept_vector(self) -> np.ndarray:
        return np.array([self.intercepts[n] for n in self.graph.nodes])

    def noise_covariance(self) -> np.ndarray:
        return np.diag([self.noise_sd[n] ** 2 for n in self.graph.nodes])

    def mean(self) -> np.ndarray:
        return np.asarray(self.structural_matrix() @ self.intercept_vector(), dtype=float)

    def covariance(self) -> np.ndarray:
        a = self.structural_matrix()
        return np.asarray(a @ self.noise_covariance() @ a.T, dtype=float)

    def observational_distribution(self) -> Gaussian:
        return Gaussian(self.mean(), self.covariance())

    # -- sampling ------------------------------------------------------------
    def sample(self, n: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        rng = rng or np.random.default_rng()
        order = self.topological_order()
        values: dict[str, np.ndarray] = {}
        for node in order:
            u = rng.normal(0.0, self.noise_sd[node], size=n)
            x = np.full(n, self.intercepts[node], dtype=float) + u
            for p in self.graph.parents(node):
                x = x + self.weights[(p, node)] * values[p]
            values[node] = x
        return values

    # -- interventions -------------------------------------------------------
    def do(self, interventions: dict[str, float]) -> "LinearGaussianSCM":
        """Return the mutilated model under do(interventions)."""
        for v in interventions:
            if v not in self.graph.nodes:
                raise KeyError(f"unknown intervention variable {v!r}")
        edges = {(a, b) for a, b in self.graph.edges if b not in interventions}
        weights = {(a, b): w for (a, b), w in self.weights.items() if (a, b) in edges}
        noise = dict(self.noise_sd)
        intercepts = dict(self.intercepts)
        for v, val in interventions.items():
            noise[v] = 0.0
            intercepts[v] = float(val)
        return LinearGaussianSCM(CausalGraph(self.graph.nodes, edges), weights, noise, intercepts)

    def interventional_distribution(self, interventions: dict[str, float]) -> Gaussian:
        return self.do(interventions).observational_distribution()

    # -- counterfactuals -----------------------------------------------------
    def _posterior_exogenous(
        self, evidence: dict[str, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = self._index()
        a = self.structural_matrix()
        s = self.noise_covariance()
        c = self.intercept_vector()
        if not evidence:
            return np.zeros(len(idx)), s
        e_idx = [idx[k] for k in evidence]
        e_vals = np.array([float(evidence[k]) for k in evidence])
        a_e = a[e_idx, :]
        r = e_vals - a_e @ c
        sigma_xe = a_e @ s @ a_e.T
        gain = s @ a_e.T
        mu_u = gain @ safe_solve(sigma_xe, r)
        sigma_u = s - gain @ safe_solve(sigma_xe, a_e @ s)
        return mu_u, 0.5 * (sigma_u + sigma_u.T)

    def counterfactual_distribution(
        self, evidence: dict[str, float], interventions: dict[str, float]
    ) -> Gaussian:
        """p(X^{do} | evidence) via abduction -> action -> prediction.

        An intervention replaces the structural equation of each target with a
        constant, so the abducted exogenous noise of that target must be removed
        before prediction.  Leaving it in place would make ``do(X_k = v)``
        produce ``v + U_k`` instead of exactly ``v`` whenever the evidence
        carries information about ``U_k``.
        """
        modified = self.do(interventions)
        mu_u, sigma_u = self._posterior_exogenous(evidence)
        idx = self._index()
        mu_u = np.array(mu_u, dtype=float, copy=True)
        sigma_u = np.array(sigma_u, dtype=float, copy=True)
        for v in interventions:
            j = idx[v]
            mu_u[j] = 0.0
            sigma_u[j, :] = 0.0
            sigma_u[:, j] = 0.0
        a_do = modified.structural_matrix()
        c_do = modified.intercept_vector()
        mean = a_do @ (mu_u + c_do)
        cov = a_do @ sigma_u @ a_do.T
        return Gaussian(mean, cov)

    def counterfactual_point(
        self, evidence: dict[str, float], interventions: dict[str, float]
    ) -> dict[str, float]:
        dist = self.counterfactual_distribution(evidence, interventions)
        return {n: float(v) for n, v in zip(self.graph.nodes, dist.mean())}

    # -- effect identification ----------------------------------------------
    def total_causal_effect(self, cause: str, effect: str) -> float:
        """Sum over all directed paths from cause to effect."""
        idx = self._index()
        return float(self.structural_matrix()[idx[effect], idx[cause]])

    @staticmethod
    def adjustment_effect_from_data(
        data: dict[str, np.ndarray], cause: str, effect: str, adjustment: set[str]
    ) -> tuple[float, float]:
        """Backdoor-adjusted linear effect of cause on effect, with std. error.

        Regresses effect on cause plus the adjustment set.  This is the
        sample analogue of the backdoor adjustment formula; it is only
        causally interpretable when ``adjustment`` is a valid adjustment set.
        """
        y = np.asarray(data[effect], dtype=float)
        cols = [np.ones_like(y), np.asarray(data[cause], dtype=float)]
        for a in sorted(adjustment):
            cols.append(np.asarray(data[a], dtype=float))
        x = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ coef
        dof = max(len(y) - x.shape[1], 1)
        sigma2 = float(resid @ resid) / dof
        xtx_inv = np.linalg.pinv(x.T @ x)
        se = float(np.sqrt(max(sigma2 * xtx_inv[1, 1], 0.0)))
        return float(coef[1]), se

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph.to_dict(),
            "weights": [[a, b, w] for (a, b), w in self.weights.items()],
            "noise_sd": dict(self.noise_sd),
            "intercepts": dict(self.intercepts),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "LinearGaussianSCM":
        return LinearGaussianSCM(
            graph=CausalGraph.from_dict(d["graph"]),
            weights={(a, b): float(w) for a, b, w in d["weights"]},
            noise_sd={k: float(v) for k, v in d["noise_sd"].items()},
            intercepts={k: float(v) for k, v in d["intercepts"].items()},
        )
