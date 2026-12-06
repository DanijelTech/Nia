"""Bimolecular mass-action reference domain: rate = k * [A] * [B].

The domain is deliberately an elementary reaction: two reactants, first order
in each.  It is the smallest chemical mechanism that the symbolic grammar can
recover end to end, and it exercises the unit checker with concentrations and
a second-order rate constant.  The wider integer-order mass-action grammar is
covered by :func:`nia.discovery.parametric.fit_mass_action`.
"""
from __future__ import annotations

import numpy as np

from ..core.mechanism import Entity, Law, Mechanism, ValidityCondition
from ..expression import Binary, Param, Var
from ..uncertainty import Gaussian
from .base import TabularDomain

K = 1.5


class MassActionDomain(TabularDomain):
    def __init__(self) -> None:
        super().__init__(
            name="chemical_kinetics",
            inputs=["A", "B"],
            output="rate",
            bounds={"A": (0.1, 2.0), "B": (0.1, 2.0)},
            noise_sd=0.002,
        )

    def _true(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(
            K * inputs["A"] * inputs["B"], dtype=float)

    def environments(self, n_per_env: int, rng: np.random.Generator,
                     n_envs: int = 4) -> list[dict[str, np.ndarray]]:
        """Shift the two reactant ranges independently and strongly.

        The base class scales every input by the same factor.  For a product
        law that leaves the omitted reactant's variance nearly constant, so a
        single-reactant regression can look invariant by accident.  Varying
        the two widths in opposite directions exposes the omission through the
        residual variance and lets ICP identify both reactants.
        """
        if n_per_env < 0:
            raise ValueError("n_per_env must be non-negative")
        if n_envs < 2:
            raise ValueError("n_envs must be at least 2")
        envs: list[dict[str, np.ndarray]] = []
        factors = np.linspace(0.2, 2.0, n_envs)
        for index, factor in enumerate(factors):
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
            "mass_action_law", ["A", "B"], ["rate"],
            {"rate": Binary(
                "mul", Param("k"), Binary("mul", Var("A"), Var("B")))},
            {"k": Gaussian([K], [[1e-8]])},
            form="product_law",
            description="rate = k [A][B]")
        return Mechanism(
            id="gt_mass_action", name="Bimolecular mass action",
            domain="chemistry",
            description="Elementary bimolecular reaction with first-order "
                        "dependence on each reactant.",
            entities=[Entity("A"), Entity("B"), Entity("rate")],
            laws=[law],
            causal_edges=[("A", "rate"), ("B", "rate")],
            math_description="rate = k [A][B]",
            validity_conditions=[
                ValidityCondition.positive("A"),
                ValidityCondition.positive("B"),
            ],
            unit_map={
                "A": "mol/m^3",
                "B": "mol/m^3",
                "rate": "mol/(m^3*s)",
                "k": "m^3/(mol*s)",
            },
            limitations=[
                "elementary bimolecular step",
                "constant temperature and ionic strength",
                "ideal dilute solution",
            ],
        )
