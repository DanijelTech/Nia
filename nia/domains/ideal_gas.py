"""Ideal-gas reference domain: P = k * T / V."""
from __future__ import annotations

import numpy as np

from ..core.mechanism import Entity, Law, Mechanism, ValidityCondition
from ..expression import Binary, Param, Var
from ..uncertainty import Gaussian
from .base import TabularDomain

K = 8.314


class IdealGasDomain(TabularDomain):
    def __init__(self) -> None:
        super().__init__(name="ideal_gas", inputs=["T", "V"], output="P",
                         bounds={"T": (200.0, 400.0), "V": (0.01, 0.05)}, noise_sd=0.5)

    def _true(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(K * inputs["T"] / inputs["V"], dtype=float)

    def ground_truth_mechanism(self) -> Mechanism:
        law = Law("ideal_gas_law", ["T", "V"], ["P"],
                  {"P": Binary("mul", Param("k"), Binary("div", Var("T"), Var("V")))},
                  {"k": Gaussian([K], [[1e-6]])}, form="ratio_law",
                  description="P = k T / V")
        return Mechanism(
            id="gt_ideal_gas", name="Ideal gas law", domain="thermodynamics",
            description="Pressure of a dilute gas at fixed amount.",
            entities=[Entity("T"), Entity("V"), Entity("P")],
            relations=[], laws=[law], causal_edges=[("T", "P"), ("V", "P")],
            math_description="P V = n R T with n R = k",
            validity_conditions=[ValidityCondition.positive("T"), ValidityCondition.positive("V")],
            unit_map={"T": "K", "V": "m^3", "P": "Pa", "k": "J/K"},
            limitations=["dilute gas; fails near condensation", "constant amount of substance"],
        )
