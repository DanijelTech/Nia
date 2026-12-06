"""Darcy's-law reference domain: Q = K * A * i.

This is a groundwater-flow mechanism from geology: discharge is proportional
to cross-sectional area and hydraulic gradient, with hydraulic conductivity as
the constant.  It is the second multi-input reference domain and exercises the
same product-law grammar as the bimolecular chemistry domain.
"""
from __future__ import annotations

import numpy as np

from ..core.mechanism import Entity, Law, Mechanism, ValidityCondition
from ..expression import Binary, Param, Var
from ..uncertainty import Gaussian
from .base import TabularDomain

K = 1.0e-3


class DarcyDomain(TabularDomain):
    def __init__(self) -> None:
        super().__init__(
            name="darcy_flow",
            inputs=["area", "gradient"],
            output="flow",
            bounds={"area": (1.0, 10.0), "gradient": (0.001, 0.1)},
            noise_sd=1.0e-7,
        )

    def _true(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(
            K * inputs["area"] * inputs["gradient"], dtype=float)

    def environments(self, n_per_env: int, rng: np.random.Generator,
                     n_envs: int = 4) -> list[dict[str, np.ndarray]]:
        """Shift area and gradient widths in opposite directions."""
        if n_per_env < 0:
            raise ValueError("n_per_env must be non-negative")
        if n_envs < 2:
            raise ValueError("n_envs must be at least 2")
        envs: list[dict[str, np.ndarray]] = []
        factors = np.linspace(0.2, 2.0, n_envs)
        for factor in factors:
            bounds: dict[str, tuple[float, float]] = {}
            for position, name in enumerate(self.inputs):
                low, high = self.bounds[name]
                middle = 0.5 * (low + high)
                half = 0.5 * (high - low)
                width = half * (factor if position % 2 == 0 else 1.0 / factor)
                bounds[name] = (max(low, middle - width),
                                min(high, middle + width))
            envs.append(self.sample(n_per_env, rng, bounds))
        return envs

    def ground_truth_mechanism(self) -> Mechanism:
        law = Law(
            "darcy_law", ["area", "gradient"], ["flow"],
            {"flow": Binary(
                "mul", Param("K"),
                Binary("mul", Var("area"), Var("gradient")))},
            {"K": Gaussian([K], [[1e-12]])},
            form="product_law",
            description="Q = K A i")
        return Mechanism(
            id="gt_darcy", name="Darcy's law", domain="geology",
            description="Steady groundwater discharge through a porous medium.",
            entities=[Entity("area"), Entity("gradient"), Entity("flow")],
            laws=[law],
            causal_edges=[("area", "flow"), ("gradient", "flow")],
            math_description="Q = K A i",
            validity_conditions=[
                ValidityCondition.positive("area"),
                ValidityCondition.positive("gradient"),
            ],
            unit_map={
                "area": "m^2",
                "gradient": "1",
                "flow": "m^3/s",
                "K": "m/s",
            },
            limitations=[
                "laminar flow",
                "homogeneous isotropic porous medium",
                "constant fluid properties",
            ],
        )
