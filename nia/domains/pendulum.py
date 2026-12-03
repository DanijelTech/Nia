"""Pendulum reference domain: a nonlinear ODE mechanism."""
from __future__ import annotations

import numpy as np

from ..expression import Binary, Expr, Param, Unary, Var
from ..models.dynamical import ODEModel


class PendulumDomain:
    name = "pendulum"
    state_names = ["theta", "omega"]
    param_names = ["g_over_L", "damping"]
    truth_params = {"g_over_L": 9.81, "damping": 0.2}

    def derivatives(self) -> dict[str, Expr]:
        theta, omega = Var("theta"), Var("omega")
        return {
            "theta": omega,
            "omega": Binary("sub",
                            Unary("neg", Binary("mul", Param("g_over_L"), Unary("sin", theta))),
                            Binary("mul", Param("damping"), omega)),
        }

    def ground_truth_ode(self) -> ODEModel:
        return ODEModel(self.state_names, self.derivatives(), self.param_names,
                        dict(self.truth_params))

    def sample_trajectory(
        self, n_times: int = 120, t_max: float = 6.0,
        theta0: float = 0.8, noise_sd: float = 0.01,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], ODEModel]:
        rng = rng or np.random.default_rng(0)
        times = np.linspace(0.0, t_max, n_times)
        model = self.ground_truth_ode()
        clean = model.simulate({"theta": theta0, "omega": 0.0}, times)
        observed = {k: v + rng.normal(0.0, noise_sd, size=v.size) for k, v in clean.items()}
        return times, observed, model

    def fit_from_trajectory(
        self,
        times: np.ndarray,
        observed: dict[str, np.ndarray],
        initial_state: dict[str, float] | None = None,
        initial_params: dict[str, float] | None = None,
        bounds: tuple[list[float], list[float]] | None = None,
        substeps: int = 4,
    ) -> ODEModel:
        """Fit the pendulum's parameters from an observed trajectory."""
        return ODEModel.fit(
            self.state_names,
            self.derivatives(),
            self.param_names,
            times,
            observed,
            initial_state or {"theta": 0.8, "omega": 0.0},
            initial_params or {"g_over_L": 8.0, "damping": 0.5},
            bounds=bounds,
            substeps=substeps,
        )
