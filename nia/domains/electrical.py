"""Ohm's-law reference domain: I = V / R (structurally a ratio law)."""
from __future__ import annotations

import numpy as np

from ..core.mechanism import Entity, Law, Mechanism, ValidityCondition
from ..expression import Binary, Param, Var
from ..uncertainty import Gaussian
from .base import TabularDomain


class OhmDomain(TabularDomain):
    def __init__(self) -> None:
        super().__init__(name="electrical", inputs=["V", "R"], output="I",
                         bounds={"V": (1.0, 10.0), "R": (1.0, 100.0)}, noise_sd=0.01)

    def _true(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(inputs["V"] / inputs["R"], dtype=float)

    def ground_truth_mechanism(self) -> Mechanism:
        law = Law("ohm_law", ["V", "R"], ["I"],
                  {"I": Binary("mul", Param("a"), Binary("div", Var("V"), Var("R")))},
                  {"a": Gaussian([1.0], [[1e-8]])}, form="ratio_law",
                  description="I = a V / R")
        return Mechanism(
            id="gt_ohm", name="Ohm's law", domain="electromagnetism",
            description="Current through an ohmic conductor.",
            entities=[Entity("V"), Entity("R"), Entity("I")],
            laws=[law], causal_edges=[("V", "I"), ("R", "I")],
            math_description="I = V / R",
            validity_conditions=[ValidityCondition.positive("V"), ValidityCondition.positive("R")],
            unit_map={"V": "V", "R": "ohm", "I": "A", "a": "1"},
            limitations=["ohmic (linear) conductor", "constant temperature"],
        )
