"""Non-additive invertible structural causal models.

The additive-noise SCM in :mod:`nia.causal.nonlinear` assumes
``X = f(parents) + U``.  Many mechanisms are not additive: a multiplicative
shock, a log-normal rate or a saturating response all enter non-additively.
This module represents a wider class,

``X = f(parents, U)``

where ``f`` is monotone in the exogenous variable ``U`` on a declared interval.
Monotonicity makes abduction invertible: given every parent and an observed
value, ``U`` is recovered by a bracketed root search.  When only a subset of
nodes is observed, the posterior over ``U`` is sampled with a random-walk
Metropolis-Hastings chain instead of pretending that a point abduction is a
posterior.  The chain reports its acceptance rate and effective sample size.

The sensitivity analysis adds an explicit latent confounder to the graph and
reports how the observational association departs from the interventional
effect across a grid of confounder strengths.  It is a nonlinear analogue of
:func:`nia.causal.identification.linear_omitted_bias_bounds`, not a proof that
an effect is identified.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq

from ..expression import Binary, Const, Expr, Unary, Var, bind_parameters
from ..uncertainty import Empirical
from .graph import CausalGraph
from .nonlinear import CounterfactualResult

_NOISE_NAME = "U"
_CONFOUNDER_NAME = "__confounder__"


@dataclass(frozen=True)
class MCMCResult:
    noise_samples: dict[str, np.ndarray]
    log_posterior: np.ndarray
    acceptance_rate: float
    effective_sample_size: float

    def summary(self) -> dict[str, Any]:
        return {
            "acceptance_rate": self.acceptance_rate,
            "effective_sample_size": self.effective_sample_size,
            "samples": int(self.log_posterior.size),
            "mean_log_posterior": float(np.mean(self.log_posterior)),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "noise_samples": {
                name: values.tolist()
                for name, values in self.noise_samples.items()
            },
            "log_posterior": self.log_posterior.tolist(),
        }


@dataclass(frozen=True)
class SensitivityPoint:
    delta: float
    gamma: float
    observational_effect: float
    interventional_effect: float
    bias: float

    def to_dict(self) -> dict[str, float]:
        return {
            "delta": self.delta,
            "gamma": self.gamma,
            "observational_effect": self.observational_effect,
            "interventional_effect": self.interventional_effect,
            "bias": self.bias,
        }


@dataclass(frozen=True)
class SensitivityReport:
    treatment: str
    outcome: str
    points: list[SensitivityPoint]
    bias_lower: float
    bias_upper: float
    max_abs_bias: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "points": [point.to_dict() for point in self.points],
            "bias_lower": self.bias_lower,
            "bias_upper": self.bias_upper,
            "max_abs_bias": self.max_abs_bias,
        }


def _autocorrelation_ess(chain: np.ndarray) -> float:
    """Effective sample size from the initial-positive autocorrelation sum."""
    chain = np.asarray(chain, dtype=float).reshape(-1)
    n = chain.size
    if n < 3:
        return float(n)
    centred = chain - float(np.mean(chain))
    variance = float(np.var(centred, ddof=1))
    if variance <= 0.0:
        return float(n)
    full = np.correlate(centred, centred, mode="full")[n - 1:]
    acf = full / (variance * n)
    rho_sum = 0.0
    for lag in range(1, n):
        if acf[lag] <= 0.0:
            break
        rho_sum += float(acf[lag])
    return float(n / (1.0 + 2.0 * rho_sum))


@dataclass
class InvertibleSCM:
    """A structural causal model ``X = f(parents, U)`` monotone in ``U``."""

    graph: CausalGraph
    equations: dict[str, Expr]
    noise_sd: dict[str, float]
    u_bounds: tuple[float, float] = (-8.0, 8.0)

    def __post_init__(self) -> None:
        nodes = set(self.graph.nodes)
        if set(self.equations) != nodes:
            raise ValueError("equations must be defined for every graph node")
        if set(self.noise_sd) != nodes:
            raise ValueError("noise_sd must be defined for every graph node")
        low, high = self.u_bounds
        if not low < high:
            raise ValueError("u_bounds must be an increasing interval")
        for node in self.graph.nodes:
            parents = self.graph.parents(node)
            used = self.equations[node].variables()
            if not used <= parents | {_NOISE_NAME}:
                raise ValueError(
                    f"equation for {node!r} uses symbols outside its parents "
                    f"and {_NOISE_NAME!r}: "
                    f"{sorted(used - parents - {_NOISE_NAME})}")
            if float(self.noise_sd[node]) < 0.0:
                raise ValueError(f"noise_sd for {node!r} must be non-negative")

    def topological_order(self) -> list[str]:
        indegree = {node: len(self.graph.parents(node))
                    for node in self.graph.nodes}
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

    def _evaluate(self, node: str, values: dict[str, np.ndarray],
                  noise: np.ndarray) -> np.ndarray:
        env: dict[str, float | np.ndarray] = {
            parent: values[parent] for parent in self.graph.parents(node)
        }
        env[_NOISE_NAME] = noise
        result = np.asarray(self.equations[node].evaluate(env), dtype=float)
        if result.ndim == 0:
            n = np.asarray(noise).size
            result = np.full(n, float(result))
        return result

    def simulate_with_noise(self, noise: dict[str, np.ndarray]
                            ) -> dict[str, np.ndarray]:
        if not noise:
            raise ValueError("noise must provide one array per node")
        n = next(iter(noise.values())).size
        for node in self.graph.nodes:
            if np.asarray(noise[node]).size != n:
                raise ValueError("all noise arrays must have equal length")
        values: dict[str, np.ndarray] = {}
        for node in self.topological_order():
            values[node] = self._evaluate(
                node, values, np.asarray(noise[node], dtype=float))
        return values

    def sample(self, n: int, rng: np.random.Generator | None = None
               ) -> dict[str, np.ndarray]:
        if n < 1:
            raise ValueError("n must be positive")
        rng = rng or np.random.default_rng(0)
        noise = {
            node: rng.normal(0.0, self.noise_sd[node], size=n)
            for node in self.graph.nodes
        }
        return self.simulate_with_noise(noise)

    def do(self, interventions: dict[str, float]) -> "InvertibleSCM":
        for node in interventions:
            if node not in self.graph.nodes:
                raise KeyError(f"unknown intervention variable {node!r}")
        equations = dict(self.equations)
        noise = dict(self.noise_sd)
        for node, value in interventions.items():
            equations[node] = Const(float(value))
            noise[node] = 0.0
        edges = {(a, b) for a, b in self.graph.edges if b not in interventions}
        return InvertibleSCM(
            CausalGraph(self.graph.nodes, edges), equations, noise,
            self.u_bounds)

    def interventional_distribution(self, interventions: dict[str, float],
                                    n_samples: int = 4000,
                                    rng: np.random.Generator | None = None
                                    ) -> Empirical:
        samples = self.do(interventions).sample(n_samples, rng)
        matrix = np.column_stack(
            [samples[node] for node in self.graph.nodes])
        return Empirical(matrix)

    def interventional_mean(self, interventions: dict[str, float],
                            n_samples: int = 4000,
                            rng: np.random.Generator | None = None
                            ) -> dict[str, float]:
        values = self.interventional_distribution(
            interventions, n_samples, rng).mean()
        return {node: float(values[i])
                for i, node in enumerate(self.graph.nodes)}

    def _invert(self, node: str, values: dict[str, np.ndarray],
                observed: float) -> float:
        low, high = self.u_bounds

        def residual(u: float) -> float:
            evaluated = self._evaluate(
                node, values, np.array([u], dtype=float))
            return float(evaluated[0]) - observed

        low_value = residual(low)
        high_value = residual(high)
        if low_value == 0.0:
            return float(low)
        if high_value == 0.0:
            return float(high)
        if low_value * high_value > 0.0:
            raise ValueError(
                f"cannot invert equation for {node!r} on u_bounds "
                f"{self.u_bounds}: residual does not change sign")
        return float(brentq(residual, low, high, xtol=1e-12, maxiter=200))

    def abduct_exact(self, evidence: dict[str, float]) -> dict[str, float]:
        """Recover ``U`` exactly when every node is observed."""
        missing = [node for node in self.graph.nodes if node not in evidence]
        if missing:
            raise ValueError(
                "exact abduction requires every node; missing "
                f"{sorted(missing)}")
        for node in evidence:
            if node not in self.graph.nodes:
                raise KeyError(f"unknown evidence variable {node!r}")
        values: dict[str, np.ndarray] = {}
        noise: dict[str, float] = {}
        for node in self.topological_order():
            observed = float(evidence[node])
            u = self._invert(node, values, observed)
            noise[node] = u
            values[node] = np.array([observed], dtype=float)
        return noise

    def _log_posterior(self, u: np.ndarray, evidence: dict[str, float],
                       likelihood_sd: dict[str, float] | None) -> float:
        nodes = list(self.graph.nodes)
        index = {node: i for i, node in enumerate(nodes)}
        noise = {node: np.array([u[index[node]]], dtype=float)
                 for node in nodes}
        try:
            values = self.simulate_with_noise(noise)
        except (ValueError, ZeroDivisionError, FloatingPointError):
            return float("-inf")
        log_probability = 0.0
        for node in nodes:
            sd = float(self.noise_sd[node])
            if sd > 0.0:
                log_probability -= 0.5 * (u[index[node]] / sd) ** 2
            elif abs(u[index[node]]) > 1e-9:
                return float("-inf")
        for node, observed in evidence.items():
            if likelihood_sd is not None and node in likelihood_sd:
                sd = float(likelihood_sd[node])
            else:
                sd = float(self.noise_sd[node])
            if sd <= 0.0:
                sd = 1e-6
            residual = (float(values[node][0]) - float(observed)) / sd
            if not np.isfinite(residual):
                return float("-inf")
            log_probability -= 0.5 * residual ** 2
        return float(log_probability)

    def mcmc_abduction(
        self,
        evidence: dict[str, float],
        n_samples: int = 5000,
        burn_in: int = 1000,
        step_scale: float | None = None,
        likelihood_sd: dict[str, float] | None = None,
        rng: np.random.Generator | None = None,
    ) -> MCMCResult:
        """Random-walk Metropolis-Hastings posterior over ``U`` given evidence."""
        if not evidence:
            raise ValueError("abduction needs at least one evidence variable")
        if n_samples < 100:
            raise ValueError("n_samples must be at least 100")
        if burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        for node in evidence:
            if node not in self.graph.nodes:
                raise KeyError(f"unknown evidence variable {node!r}")
        rng = rng or np.random.default_rng(0)
        nodes = list(self.graph.nodes)
        index = {node: i for i, node in enumerate(nodes)}
        sd = np.array([self.noise_sd[node] for node in nodes], dtype=float)
        if step_scale is None:
            positive = sd[sd > 0.0]
            step_scale = (0.5 * float(np.mean(positive))
                          if positive.size else 0.1)
        if step_scale <= 0.0:
            raise ValueError("step_scale must be positive")
        initial = np.zeros(len(nodes))
        try:
            exact = self.abduct_exact(evidence)
            initial = np.array([exact[node] for node in nodes], dtype=float)
        except (ValueError, KeyError):
            pass
        current = initial.copy()
        current_logp = self._log_posterior(current, evidence, likelihood_sd)
        if not np.isfinite(current_logp):
            current = np.zeros(len(nodes))
            current_logp = self._log_posterior(
                current, evidence, likelihood_sd)
        samples = np.zeros((n_samples, len(nodes)))
        logps = np.zeros(n_samples)
        accepted = 0
        total = burn_in + n_samples
        for iteration in range(total):
            proposal = current + rng.normal(
                0.0, step_scale, size=len(nodes))
            proposal_logp = self._log_posterior(
                proposal, evidence, likelihood_sd)
            log_ratio = proposal_logp - current_logp
            if np.log(rng.random()) < log_ratio:
                current = proposal
                current_logp = proposal_logp
                if iteration >= burn_in:
                    accepted += 1
            if iteration >= burn_in:
                samples[iteration - burn_in] = current
                logps[iteration - burn_in] = current_logp
        if accepted == 0:
            raise RuntimeError(
                "MCMC abduction accepted no proposal; increase step_scale")
        noise_samples = {
            node: np.asarray(samples[:, index[node]], dtype=float)
            for node in nodes
        }
        ess = min(_autocorrelation_ess(values)
                  for values in noise_samples.values())
        return MCMCResult(
            noise_samples=noise_samples,
            log_posterior=logps,
            acceptance_rate=accepted / max(n_samples, 1),
            effective_sample_size=float(ess),
        )

    def counterfactual_distribution(
        self,
        evidence: dict[str, float],
        interventions: dict[str, float],
        n_samples: int = 5000,
        burn_in: int = 1000,
        step_scale: float | None = None,
        likelihood_sd: dict[str, float] | None = None,
        rng: np.random.Generator | None = None,
    ) -> CounterfactualResult:
        nodes = list(self.graph.nodes)
        if all(node in evidence for node in nodes):
            exact = self.abduct_exact(evidence)
            modified = self.do(interventions)
            counterfactual_noise = {
                node: np.array([exact[node]], dtype=float)
                for node in nodes
            }
            for node in interventions:
                counterfactual_noise[node] = np.zeros(1)
            values = modified.simulate_with_noise(counterfactual_noise)
            matrix = np.column_stack([values[node] for node in nodes])
            return CounterfactualResult(Empirical(matrix), 1.0, [], nodes)
        result = self.mcmc_abduction(
            evidence, n_samples, burn_in, step_scale, likelihood_sd, rng)
        modified = self.do(interventions)
        counterfactual_noise = {
            node: np.asarray(
                result.noise_samples[node], dtype=float).copy()
            for node in nodes
        }
        for node in interventions:
            counterfactual_noise[node] = np.zeros_like(
                counterfactual_noise[node])
        values = modified.simulate_with_noise(counterfactual_noise)
        matrix = np.column_stack([values[node] for node in nodes])
        return CounterfactualResult(
            Empirical(matrix), result.effective_sample_size, [], nodes)

    def counterfactual_point(self, evidence: dict[str, float],
                             interventions: dict[str, float],
                             n_samples: int = 5000,
                             burn_in: int = 1000,
                             rng: np.random.Generator | None = None
                             ) -> dict[str, float]:
        return self.counterfactual_distribution(
            evidence, interventions, n_samples, burn_in,
            rng=rng).mean()

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph": self.graph.to_dict(),
            "equations": {
                node: expression.to_dict()
                for node, expression in self.equations.items()
            },
            "noise_sd": dict(self.noise_sd),
            "u_bounds": [float(self.u_bounds[0]), float(self.u_bounds[1])],
        }

    @staticmethod
    def from_dict(payload: dict[str, Any]) -> "InvertibleSCM":
        bounds = payload.get("u_bounds", [-8.0, 8.0])
        return InvertibleSCM(
            CausalGraph.from_dict(payload["graph"]),
            {
                node: Expr.from_dict(expression)
                for node, expression in payload["equations"].items()
            },
            {
                node: float(value)
                for node, value in payload["noise_sd"].items()
            },
            (float(bounds[0]), float(bounds[1])),
        )


def _confounded_scm(scm: InvertibleSCM, treatment: str, outcome: str,
                    delta: float, gamma: float) -> InvertibleSCM:
    if treatment == outcome:
        raise ValueError("treatment and outcome must be different nodes")
    if _CONFOUNDER_NAME in scm.graph.nodes:
        raise ValueError(
            f"graph already contains the reserved node {_CONFOUNDER_NAME!r}")
    nodes = [*scm.graph.nodes, _CONFOUNDER_NAME]
    edges = set(scm.graph.edges)
    edges.add((_CONFOUNDER_NAME, treatment))
    edges.add((_CONFOUNDER_NAME, outcome))
    equations = dict(scm.equations)
    equations[_CONFOUNDER_NAME] = Var(_NOISE_NAME)
    equations[treatment] = Binary(
        "add", equations[treatment],
        Binary("mul", Const(float(delta)), Var(_CONFOUNDER_NAME)))
    equations[outcome] = Binary(
        "add", equations[outcome],
        Binary("mul", Const(float(gamma)), Var(_CONFOUNDER_NAME)))
    noise = dict(scm.noise_sd)
    noise[_CONFOUNDER_NAME] = 1.0
    return InvertibleSCM(
        CausalGraph(nodes, edges), equations, noise, scm.u_bounds)


def latent_confounder_sensitivity(
    scm: InvertibleSCM,
    treatment: str,
    outcome: str,
    *,
    deltas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    gammas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    n_samples: int = 4000,
    step: float = 1.0,
    rng: np.random.Generator | None = None,
) -> SensitivityReport:
    """Quantify nonlinear omitted-confounder bias over a strength grid.

    The observational effect is the least-squares slope of ``outcome`` on
    ``treatment`` in the confounded model.  The interventional effect is
    ``E[Y | do(X = c + step/2)] - E[Y | do(X = c - step/2)]``.  Their
    difference is the bias; the report exposes its range instead of hiding it
    behind a single point estimate.
    """
    if treatment not in scm.graph.nodes:
        raise KeyError(f"unknown treatment {treatment!r}")
    if outcome not in scm.graph.nodes:
        raise KeyError(f"unknown outcome {outcome!r}")
    if treatment == outcome:
        raise ValueError("treatment and outcome must be different nodes")
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")
    if step <= 0.0:
        raise ValueError("step must be positive")
    if not deltas or not gammas:
        raise ValueError("deltas and gammas must be non-empty")
    rng = rng or np.random.default_rng(0)
    points: list[SensitivityPoint] = []
    for delta in deltas:
        for gamma in gammas:
            confounded = _confounded_scm(
                scm, treatment, outcome, delta, gamma)
            observed = confounded.sample(n_samples, rng)
            x = np.asarray(observed[treatment], dtype=float)
            y = np.asarray(observed[outcome], dtype=float)
            centred_x = x - float(np.mean(x))
            centred_y = y - float(np.mean(y))
            denominator = float(centred_x @ centred_x)
            observational = (float(centred_x @ centred_y) / denominator
                             if denominator > 0.0 else 0.0)
            centre = float(np.mean(x))
            low = confounded.interventional_mean(
                {treatment: centre - step / 2.0}, n_samples, rng)[outcome]
            high = confounded.interventional_mean(
                {treatment: centre + step / 2.0}, n_samples, rng)[outcome]
            interventional = high - low
            points.append(SensitivityPoint(
                delta=float(delta),
                gamma=float(gamma),
                observational_effect=float(observational),
                interventional_effect=float(interventional),
                bias=float(observational - interventional),
            ))
    biases = [point.bias for point in points]
    return SensitivityReport(
        treatment=treatment,
        outcome=outcome,
        points=points,
        bias_lower=float(min(biases)),
        bias_upper=float(max(biases)),
        max_abs_bias=float(max(abs(value) for value in biases)),
    )


def fit_invertible_scm(
    data: dict[str, np.ndarray],
    graph: CausalGraph,
    *,
    noise_kind: str = "multiplicative",
    max_params: int = 3,
    include_trig: bool = True,
) -> InvertibleSCM:
    """Fit a non-additive SCM from observations.

    ``noise_kind="multiplicative"`` fits ``log(X) = f(parents) + U`` and
    returns ``X = exp(f(parents)) * exp(U)``.  It requires strictly positive
    observations and raises instead of silently shifting the target.
    ``noise_kind="additive"`` fits ``X = f(parents) + U`` and is provided so
    the invertible and additive families can be compared on one interface.
    """
    from ..discovery.parametric import select_parametric

    if noise_kind not in {"additive", "multiplicative"}:
        raise ValueError(
            "noise_kind must be 'additive' or 'multiplicative'")
    for node in graph.nodes:
        if node not in data:
            raise ValueError(f"missing observations for node {node!r}")
    n = next(iter(data.values())).size
    equations: dict[str, Expr] = {}
    noise_sd: dict[str, float] = {}
    for node in graph.nodes:
        parents = sorted(graph.parents(node))
        target = np.asarray(data[node], dtype=float)
        if noise_kind == "multiplicative":
            if np.any(target <= 0.0):
                raise ValueError(
                    f"multiplicative noise needs positive {node!r} observations")
            fitted_target = np.log(target)
        else:
            fitted_target = target
        if not parents:
            mean = float(np.mean(fitted_target))
            baseline: Expr = Const(mean)
            residual_sd = float(np.std(fitted_target))
        else:
            variables = {
                parent: np.asarray(data[parent], dtype=float)
                for parent in parents
            }
            model = select_parametric(
                variables, fitted_target, max_params, include_trig)
            baseline = bind_parameters(model.expr, model.params)
            residual_sd = float(np.sqrt(model.rss / max(n - 1, 1)))
        residual_sd = max(residual_sd, 1e-9)
        if noise_kind == "multiplicative":
            equations[node] = Binary(
                "mul", Unary("exp", baseline),
                Unary("exp", Var(_NOISE_NAME)))
        else:
            equations[node] = Binary("add", baseline, Var(_NOISE_NAME))
        noise_sd[node] = residual_sd
    return InvertibleSCM(graph, equations, noise_sd)
