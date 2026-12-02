"""Pendulum reference domain: a nonlinear ODE mechanism."""
from __future__ import annotations

import numpy as np

from ..expression import Binary, Param, Unary, Var
from ..models.dynamical import ODEModel


class PendulumDomain:
    name = "pendulum"

    def ground_truth_ode(self) -> ODEModel:
        theta, omega = Var("theta"), Var("omega")
        derivatives = {
            "theta": omega,
            "omega": Binary("sub",
                            Unary("neg", Binary("mul", Param("g_over_L"), Unary("sin", theta))),
                            Binary("mul", Param("damping"), omega)),
        }
        return ODEModel(["theta", "omega"], derivatives, ["g_over_L", "damping"],
                        {"g_over_L": 9.81, "damping": 0.2})

    def sample_trajectory(self, n_times: int = 120, t_max: float = 6.0,
                          theta0: float = 0.8, noise_sd: float = 0.01,
                          rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(0)
        times = np.linspace(0.0, t_max, n_times)
        model = self.ground_truth_ode()
        clean = model.simulate({"theta": theta0, "omega": 0.0}, times)
        observed = {k: v + rng.normal(0.0, noise_sd, size=v.size) for k, v in clean.items()}
        return times, observed, model
