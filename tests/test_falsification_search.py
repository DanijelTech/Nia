import numpy as np

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.expression import Binary, Param, Var
from nia.research.falsification import FalsificationSearch
from nia.uncertainty import Gaussian


class StepAdapter:
    can_intervene = True
    is_external = False

    def run(self, point):
        x = point["x"]
        return {"y": 2.0 * x if x <= 10.0 else 100.0}

    def observe(self, limit, rng):
        x = np.linspace(0.0, 10.0, 50)
        return {"x": x, "y": 2.0 * x}


class ObservationalAdapter:
    can_intervene = False
    is_external = True

    def observe(self, limit, rng):
        x = np.linspace(0.0, 10.0, 50)
        return {"x": x, "y": 2.0 * x}


def _mechanism() -> Mechanism:
    law = Law(
        "toy_law", ["x"], ["y"],
        {"y": Binary("mul", Param("a"), Var("x"))},
        {"a": Gaussian([2.0], [[1e-12]])})
    return Mechanism(
        id="toy", name="toy", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[law], causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 12.0)])


def test_falsification_search_finds_an_interventional_counterexample():
    result = FalsificationSearch(
        budget=40, threshold=0.5, rng=np.random.default_rng(0)).search(
            _mechanism(), StepAdapter())
    assert result.refuted is True
    assert result.best is not None
    assert result.best["x"] > 10.0
    assert result.relative_error > 0.5


def test_falsification_search_without_adapter_is_blocked_not_faked():
    result = FalsificationSearch().search(_mechanism(), None)
    assert result.refuted is False
    assert result.best is None
    assert result.reason == "no adapter"


def test_falsification_search_observational_no_counterexample():
    result = FalsificationSearch(
        budget=40, threshold=0.5, rng=np.random.default_rng(0)).search(
            _mechanism(), ObservationalAdapter())
    assert result.refuted is False
    assert result.tried > 0
