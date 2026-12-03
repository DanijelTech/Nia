"""Additive-noise nonlinear structural causal models.

Each node is ``X = f(parents) + U`` with independent Gaussian noise ``U``.
Abduction is solved as a multi-start penalised least-squares problem with a
weak prior: the evidence residuals dominate and the prior only breaks ties.
The posterior over ``U`` is approximated by importance sampling from the prior
with a Gaussian soft-evidence kernel whose width is the structural noise scale.
This is an explicit approximation, not a full Bayesian posterior.  A separate
multi-start optimisation reports the penalised modes and their weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from ..expression import Binary, Const, Expr, Param, Unary, Var
from ..uncertainty import Empirical
from .graph import CausalGraph


@dataclass
class AbductionSolution:
    noise: dict[str, float]
    loss: float
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {"noise": dict(self.noise), "loss": self.loss, "weight": self.weight}


@dataclass
class CounterfactualResult:
    distribution: Empirical
    effective_sample_size: float
    modes: list[AbductionSolution] = field(default_factory=list)
    node_order: list[str] = field(default_factory=list)

    def mean(self) -> dict[str, float]:
        values = self.distribution.mean()
        return {name: float(values[i]) for i, name in enumerate(self.node_order)}


def _bind_params(expr: Expr, params: dict[str, float]) -> Expr:
    if isinstance(expr, Param):
        if expr.name not in params:
            raise KeyError(f"missing fitted parameter {expr.name!r}")
        return Const(float(params[expr.name]))
    if isinstance(expr, (Const, Var)):
        return expr
    if isinstance(expr, Unary):
        return Unary(expr.op, _bind_params(expr.arg, params))
    if isinstance(expr, Binary):
        return Binary(expr.op, _bind_params(expr.left, params),
                      _bind_params(expr.right, params))
    raise TypeError(f"cannot bind parameters in {type(expr).__name__}")


@dataclass
class NonlinearSCM:
    graph: CausalGraph
    equations: dict[str, Expr]
    noise_sd: dict[str, float]

    def __post_init__(self) -> None:
        nodes = set(self.graph.nodes)
        if set(self.equations) != nodes:
            raise ValueError("equations must be defined for every graph node")
        if set(self.noise_sd) != nodes:
            raise ValueError("noise_sd must be defined for every graph node")
        for node in self.graph.nodes:
            parents = self.graph.parents(node)
            used = self.equations[node].variables()
            if not used <= parents:
                raise ValueError(
                    f"equation for {node!r} uses non-parents {sorted(used - parents)}")
            if float(self.noise_sd[node]) < 0.0:
                raise ValueError(f"noise_sd for {node!r} must be non-negative")

    def topological_order(self) -> list[str]:
        indegree = {node: len(self.graph.parents(node)) for node in self.graph.nodes}
        queue = [node for node in self.graph.nodes if indegree[node] == 0]
        order: list[str] = []
        while queue:
            current = queue.pop(0)
            order.append(current)
            for child in sorted(self.graph.children(current)):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if len(order) != len(self.graph.nodes):
            raise ValueError("graph is cyclic")
        return order

    def _evaluate(self, node: str, values: dict[str, np.ndarray], n: int) -> np.ndarray:
        parents = {parent: values[parent] for parent in self.graph.parents(node)}
        result = np.asarray(self.equations[node].evaluate(parents), dtype=float)
        if result.ndim == 0:
            result = np.full(n, float(result))
        return result

    def simulate_with_noise(self, noise: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        n = next(iter(noise.values())).size if noise else 0
        values: dict[str, np.ndarray] = {}
        for node in self.topological_order():
            values[node] = (self._evaluate(node, values, n)
                            + np.asarray(noise[node], dtype=float))
        return values

    def sample(self, n: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        if n < 1:
            raise ValueError("n must be positive")
        rng = rng or np.random.default_rng(0)
        noise = {node: rng.normal(0.0, self.noise_sd[node], size=n)
                 for node in self.graph.nodes}
        return self.simulate_with_noise(noise)

    def do(self, interventions: dict[str, float]) -> "NonlinearSCM":
        for node in interventions:
            if node not in self.graph.nodes:
                raise KeyError(f"unknown intervention variable {node!r}")
        equations = dict(self.equations)
        noise = dict(self.noise_sd)
        for node, value in interventions.items():
            equations[node] = Const(float(value))
            noise[node] = 0.0
        # An intervention removes every incoming edge of the target node.
        # Keeping them would leave a mutilated graph that still claims the
        # parents influence an externally fixed quantity.
        edges = {(a, b) for a, b in self.graph.edges if b not in interventions}
        mutilated = CausalGraph(self.graph.nodes, edges)
        return NonlinearSCM(mutilated, equations, noise)

    def interventional_distribution(self, interventions: dict[str, float],
                                    n_samples: int = 4000,
                                    rng: np.random.Generator | None = None
                                    ) -> Empirical:
        samples = self.do(interventions).sample(n_samples, rng)
        matrix = np.column_stack([samples[node] for node in self.graph.nodes])
        return Empirical(matrix)

    def interventional_mean(self, interventions: dict[str, float],
                            n_samples: int = 4000,
                            rng: np.random.Generator | None = None
                            ) -> dict[str, float]:
        values = self.interventional_distribution(interventions, n_samples, rng).mean()
        return {node: float(values[i]) for i, node in enumerate(self.graph.nodes)}

    def abduction(self, evidence: dict[str, float], n_starts: int = 16,
                  max_solutions: int = 8,
                  rng: np.random.Generator | None = None) -> list[AbductionSolution]:
        """Multi-start penalised least-squares abduction over the noise vector.

        The evidence residuals are scaled by the structural noise, while the
        prior term is deliberately weak (``prior_weight`` below).  The returned
        modes therefore satisfy the evidence approximately and must not be read
        as a full Bayesian MAP posterior.
        """
        if not evidence:
            raise ValueError("abduction needs at least one evidence variable")
        for node in evidence:
            if node not in self.graph.nodes:
                raise KeyError(f"unknown evidence variable {node!r}")
        rng = rng or np.random.default_rng(0)
        nodes = list(self.graph.nodes)
        index = {node: i for i, node in enumerate(nodes)}
        sd = np.array([self.noise_sd[node] for node in nodes], dtype=float)
        prior_weight = 1e-3

        def residuals(u: np.ndarray) -> np.ndarray:
            noise = {node: np.array([u[index[node]]]) for node in nodes}
            values = self.simulate_with_noise(noise)
            parts = [(float(values[node][0]) - value) / max(self.noise_sd[node], 1e-12)
                     for node, value in evidence.items()]
            parts.extend(prior_weight * u / np.clip(sd, 1e-12, None))
            return np.asarray(parts, dtype=float)

        solutions: list[AbductionSolution] = []
        for start in range(n_starts):
            if start == 0:
                initial = np.zeros(len(nodes))
            else:
                initial = rng.normal(0.0, np.clip(sd, 1e-9, None))
            result = least_squares(residuals, initial, method="trf", max_nfev=500)
            if not result.success or not np.all(np.isfinite(result.x)):
                continue
            noise = {node: float(result.x[index[node]]) for node in nodes}
            loss = float(result.fun @ result.fun)
            solutions.append(AbductionSolution(noise, loss, 0.0))
        if not solutions:
            raise RuntimeError("abduction failed to find a finite solution")
        unique: dict[tuple[float, ...], AbductionSolution] = {}
        for solution in solutions:
            key = tuple(round(solution.noise[node], 8) for node in nodes)
            if key not in unique or solution.loss < unique[key].loss:
                unique[key] = solution
        ranked = sorted(unique.values(), key=lambda item: item.loss)[:max_solutions]
        best = ranked[0].loss
        weights = np.exp(-0.5 * (np.array([item.loss for item in ranked]) - best))
        weights = weights / weights.sum()
        for item, weight in zip(ranked, weights):
            item.weight = float(weight)
        return ranked

    def posterior_noise_samples(self, evidence: dict[str, float],
                                n_samples: int = 20000, min_ess: float = 10.0,
                                rng: np.random.Generator | None = None
                                ) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
        """Importance-sampling posterior over additive noise given evidence.

        The evidence is treated as a Gaussian soft observation whose width is
        the structural noise scale.  This is an approximation used by the
        counterfactual estimator; ESS is returned so a poor approximation is
        visible rather than hidden.
        """
        if n_samples < 100:
            raise ValueError("n_samples must be at least 100")
        rng = rng or np.random.default_rng(0)
        nodes = list(self.graph.nodes)
        sd = np.array([self.noise_sd[node] for node in nodes], dtype=float)
        noise_matrix = rng.normal(0.0, np.clip(sd, 1e-12, None),
                                  size=(n_samples, len(nodes)))
        noise = {node: noise_matrix[:, i] for i, node in enumerate(nodes)}
        values = self.simulate_with_noise(noise)
        log_weights = np.zeros(n_samples)
        for node, observed in evidence.items():
            if node not in values:
                raise KeyError(f"unknown evidence variable {node!r}")
            residual = (values[node] - float(observed)) / max(self.noise_sd[node], 1e-12)
            log_weights -= 0.5 * residual ** 2
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weights = weights / weights.sum()
        ess = float(1.0 / np.sum(weights ** 2))
        if ess < min_ess:
            raise RuntimeError(
                f"effective sample size {ess:.2f} is below {min_ess}; "
                "increase n_samples or provide less extreme evidence")
        return noise, weights, ess

    def counterfactual_distribution(self, evidence: dict[str, float],
                                    interventions: dict[str, float],
                                    n_samples: int = 20000,
                                    min_ess: float = 10.0,
                                    rng: np.random.Generator | None = None
                                    ) -> CounterfactualResult:
        noise, weights, ess = self.posterior_noise_samples(
            evidence, n_samples, min_ess, rng)
        modified = self.do(interventions)
        counterfactual_noise = dict(noise)
        for node in interventions:
            counterfactual_noise[node] = np.zeros_like(noise[node])
        values = modified.simulate_with_noise(counterfactual_noise)
        matrix = np.column_stack([values[node] for node in self.graph.nodes])
        distribution = Empirical(matrix, weights)
        modes = self.abduction(evidence, rng=rng)
        return CounterfactualResult(distribution, ess, modes, list(self.graph.nodes))

    def counterfactual_point(self, evidence: dict[str, float],
                             interventions: dict[str, float],
                             n_samples: int = 20000,
                             rng: np.random.Generator | None = None
                             ) -> dict[str, float]:
        return self.counterfactual_distribution(
            evidence, interventions, n_samples, rng=rng).mean()

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph.to_dict(),
            "equations": {node: expr.to_dict() for node, expr in self.equations.items()},
            "noise_sd": dict(self.noise_sd),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "NonlinearSCM":
        return NonlinearSCM(
            CausalGraph.from_dict(d["graph"]),
            {node: Expr.from_dict(expr) for node, expr in d["equations"].items()},
            {node: float(value) for node, value in d["noise_sd"].items()},
        )


def fit_nonlinear_scm(data: dict[str, np.ndarray], graph: CausalGraph,
                      max_params: int = 3, include_trig: bool = True
                      ) -> NonlinearSCM:
    """Fit one parametric structural equation per node from observations."""
    from ..discovery.parametric import select_parametric

    for node in graph.nodes:
        if node not in data:
            raise ValueError(f"missing observations for node {node!r}")
    n = next(iter(data.values())).size
    equations: dict[str, Expr] = {}
    noise_sd: dict[str, float] = {}
    for node in graph.nodes:
        parents = sorted(graph.parents(node))
        target = np.asarray(data[node], dtype=float)
        if not parents:
            mean = float(np.mean(target))
            equations[node] = Const(mean)
            noise_sd[node] = max(float(np.std(target)), 1e-9)
            continue
        variables = {parent: np.asarray(data[parent], dtype=float) for parent in parents}
        model = select_parametric(variables, target, max_params, include_trig)
        equations[node] = _bind_params(model.expr, model.params)
        noise_sd[node] = max(float(np.sqrt(model.rss / max(n - 1, 1))), 1e-9)
    return NonlinearSCM(graph, equations, noise_sd)
