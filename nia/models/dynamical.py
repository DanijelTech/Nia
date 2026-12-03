"""Continuous-time dynamical mechanisms as expression-based ODEs.

State derivatives are serialisable expressions, so a fitted dynamical
mechanism can be stored in memory and re-simulated later.  Integration uses
fixed-step RK4 with substepping; fitting uses bounded nonlinear least squares
and reports parameter uncertainty from the Jacobian.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from ..expression import Expr
from ..numerics import nearest_psd
from ..serialization import dist_from_dict, dist_to_dict
from ..uncertainty import Distribution, Gaussian


@dataclass
class ODEModel:
    state_names: list[str]
    derivatives: dict[str, Expr]
    param_names: list[str]
    params: dict[str, float]
    param_distributions: dict[str, Distribution] = field(default_factory=dict)
    param_covariance: np.ndarray | None = None

    def __post_init__(self) -> None:
        for s in self.state_names:
            if s not in self.derivatives:
                raise ValueError(f"missing derivative for state {s!r}")
        for p in self.param_names:
            if p not in self.params:
                raise ValueError(f"missing value for parameter {p!r}")
        if self.param_covariance is not None:
            cov = np.asarray(self.param_covariance, dtype=float)
            if cov.shape != (len(self.param_names), len(self.param_names)):
                raise ValueError(
                    "param_covariance must be square with one row per parameter")
            self.param_covariance = nearest_psd(cov)

    def derivative(self, state: dict[str, float],
                   params: dict[str, float] | None = None) -> dict[str, float]:
        env = {**state, **(self.params if params is None else params)}
        return {s: float(np.asarray(self.derivatives[s].evaluate(env))) for s in self.state_names}

    def _rk4(self, state: dict[str, float], dt: float,
             params: dict[str, float] | None) -> dict[str, float]:
        k1 = self.derivative(state, params)
        s2 = {n: state[n] + 0.5 * dt * k1[n] for n in self.state_names}
        k2 = self.derivative(s2, params)
        s3 = {n: state[n] + 0.5 * dt * k2[n] for n in self.state_names}
        k3 = self.derivative(s3, params)
        s4 = {n: state[n] + dt * k3[n] for n in self.state_names}
        k4 = self.derivative(s4, params)
        return {n: state[n] + dt / 6.0 * (k1[n] + 2 * k2[n] + 2 * k3[n] + k4[n])
                for n in self.state_names}

    def simulate(self, initial_state: dict[str, float], times: np.ndarray,
                 params: dict[str, float] | None = None,
                 substeps: int = 4) -> dict[str, np.ndarray]:
        if substeps < 1:
            raise ValueError("substeps must be at least 1")
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or times.size == 0:
            raise ValueError("times must be a non-empty 1-D array")
        state = {n: float(initial_state[n]) for n in self.state_names}
        out = {n: np.zeros(times.size) for n in self.state_names}
        for n in self.state_names:
            out[n][0] = state[n]
        for i in range(1, times.size):
            dt_total = times[i] - times[i - 1]
            if dt_total < 0:
                raise ValueError("times must be non-decreasing")
            h = dt_total / substeps
            for _ in range(substeps):
                state = self._rk4(state, h, params)
            for n in self.state_names:
                out[n][i] = state[n]
        return out

    def predict_trajectory(self, initial_state: dict[str, float], times: np.ndarray,
                           params: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        return self.simulate(initial_state, times, params)

    @staticmethod
    def fit(
        state_names: list[str],
        derivatives: dict[str, Expr],
        param_names: list[str],
        times: np.ndarray,
        trajectories: dict[str, np.ndarray],
        initial_state: dict[str, float],
        initial_params: dict[str, float],
        bounds: tuple[list[float], list[float]] | None = None,
        substeps: int = 4,
    ) -> "ODEModel":
        """Fit parameters by bounded nonlinear least squares."""
        if substeps < 1:
            raise ValueError("substeps must be at least 1")
        times = np.asarray(times, dtype=float)
        for s in state_names:
            if s not in trajectories:
                raise ValueError(f"missing observed trajectory for {s!r}")
        x0 = np.array([initial_params[p] for p in param_names], dtype=float)
        lb = [-np.inf] * len(param_names) if bounds is None else list(bounds[0])
        ub = [np.inf] * len(param_names) if bounds is None else list(bounds[1])

        def residuals(theta: np.ndarray) -> np.ndarray:
            params = dict(zip(param_names, theta))
            sim = ODEModel(state_names, derivatives, param_names,
                           dict(zip(param_names, theta))).simulate(
                initial_state, times, params, substeps=substeps)
            return np.concatenate([sim[s] - np.asarray(trajectories[s], dtype=float)
                                   for s in state_names])

        result = least_squares(residuals, x0, bounds=(lb, ub), method="trf")
        if (not result.success or not np.all(np.isfinite(result.x))
                or not np.all(np.isfinite(result.fun))
                or not np.isfinite(float(result.cost))):
            raise RuntimeError(
                f"ODE parameter fit did not converge to a finite solution: {result.message}")
        params = {p: float(result.x[i]) for i, p in enumerate(param_names)}
        m = result.fun.size
        dof = max(m - len(param_names), 1)
        sigma2 = 2.0 * float(result.cost) / dof
        jac = np.asarray(result.jac, dtype=float)
        jtj = jac.T @ jac
        cov = nearest_psd(sigma2 * np.linalg.pinv(jtj))
        dists: dict[str, Distribution] = {
            p: Gaussian([params[p]], [[max(cov[i, i], 1e-12)]])
            for i, p in enumerate(param_names)
        }
        return ODEModel(state_names, derivatives, param_names, params, dists,
                        param_covariance=cov)

    def trajectory_uncertainty(
        self, initial_state: dict[str, float], times: np.ndarray,
        n_samples: int = 200, rng: np.random.Generator | None = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Monte-Carlo mean/std of trajectories under parameter uncertainty.

        When the joint parameter covariance from :meth:`fit` is available, the
        draws respect parameter correlations.  Only when no joint covariance
        exists are marginal distributions sampled independently.
        """
        rng = rng or np.random.default_rng(0)
        draws: dict[str, list[np.ndarray]] = {s: [] for s in self.state_names}
        if self.param_covariance is not None:
            means = np.array([self.params[p] for p in self.param_names], dtype=float)
            joint = rng.multivariate_normal(means, self.param_covariance, size=n_samples)
            param_draws = [
                {p: float(joint[i, j]) for j, p in enumerate(self.param_names)}
                for i in range(n_samples)
            ]
        else:
            param_draws = []
            for _ in range(n_samples):
                params = {}
                for p in self.param_names:
                    dist = self.param_distributions.get(p)
                    params[p] = (float(np.asarray(dist.sample(1, rng)).reshape(-1)[0])
                                 if dist else self.params[p])
                param_draws.append(params)
        for params in param_draws:
            sim = self.simulate(initial_state, times, params)
            for s in self.state_names:
                draws[s].append(sim[s])
        return {s: (np.mean(np.array(v), axis=0), np.std(np.array(v), axis=0))
                for s, v in draws.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_names": list(self.state_names),
            "derivatives": {k: v.to_dict() for k, v in self.derivatives.items()},
            "param_names": list(self.param_names),
            "params": dict(self.params),
            "param_distributions": {
                k: dist_to_dict(d) for k, d in self.param_distributions.items()
            },
            "param_covariance": (
                None if self.param_covariance is None
                else self.param_covariance.tolist()
            ),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ODEModel":
        dists: dict[str, Distribution] = {}
        for k, v in d.get("param_distributions", {}).items():
            if v is not None:
                dist = dist_from_dict(v)
                if dist is not None:
                    dists[k] = dist
        cov = d.get("param_covariance")
        return ODEModel(
            state_names=list(d["state_names"]),
            derivatives={k: Expr.from_dict(v) for k, v in d["derivatives"].items()},
            param_names=list(d["param_names"]),
            params={k: float(v) for k, v in d["params"].items()},
            param_distributions=dists,
            param_covariance=None if cov is None else np.asarray(cov, dtype=float),
        )
