import numpy as np
import pytest

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.core.network import MechanismNetwork
from nia.experiment import (
    design_discrimination, discriminate, observe_point,
    posterior_over_hypotheses, search_validity_boundary, shared_input_bounds,
)
from nia.expression import Binary, Const, Param, Var
from nia.memory import MemoryStore
from nia.research.agenda import ResearchAgenda, ResearchQuestion
from nia.research.execution import ResearchExecutor
from nia.uncertainty import Gaussian


def _linear() -> Mechanism:
    return Mechanism(
        id="linear", name="linear", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("linear", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([2.0], [[1e-12]])}, form="linear_law")],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 2.0)])


def _quadratic() -> Mechanism:
    return Mechanism(
        id="quadratic", name="quadratic", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("quadratic", ["x"], ["y"],
                  {"y": Binary("pow", Var("x"), Const(2.0))},
                  {}, form="power_law")],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 2.0)])


class _QuadraticAdapter:
    can_intervene = True
    is_external = False

    def run(self, point):
        return {"y": float(point["x"]) ** 2}

    def observe(self, n, rng=None):
        x = np.linspace(0.0, 2.0, n)
        return {"x": x, "y": x ** 2}


class _LinearAdapter:
    can_intervene = True
    is_external = False

    def run(self, point):
        return {"y": 2.0 * float(point["x"])}

    def observe(self, n, rng=None):
        x = np.linspace(0.0, 2.0, n)
        return {"x": x, "y": 2.0 * x}


class _ClippedAdapter:
    can_intervene = True
    is_external = False

    def run(self, point):
        x = float(point["x"])
        return {"y": 2.0 * x if x <= 1.0 else 100.0}

    def observe(self, n, rng=None):
        x = np.linspace(0.0, 2.0, n)
        y = np.where(x <= 1.0, 2.0 * x, 100.0)
        return {"x": x, "y": y}


def test_shared_input_bounds_intersects_declared_ranges():
    first = _linear()
    second = _quadratic()
    assert shared_input_bounds([first, second]) == {"x": (0.0, 2.0)}
    second.validity_conditions = []
    assert shared_input_bounds([first, second]) is None


def test_structural_eig_prefers_the_disagreement_region():
    bounds = {"x": (0.0, 2.0)}
    plan = design_discrimination(
        [_linear(), _quadratic()], bounds, "y",
        n_candidates=200, n_samples=64, rng=np.random.default_rng(0))
    assert plan.points
    best = plan.points[0]
    assert 0.25 < best.point["x"] < 1.75
    assert best.expected_information_gain > 0.0
    assert best.disagreement > 0.0
    assert plan.expected_posterior_entropy is not None


def test_posterior_updates_towards_the_generating_mechanism():
    mechanisms = [_linear(), _quadratic()]
    posterior = posterior_over_hypotheses(
        mechanisms, [{"x": 1.0, "y": 1.0}], "y",
        n_samples=32, rng=np.random.default_rng(0))
    assert posterior["quadratic"] > posterior["linear"]
    assert sum(posterior.values()) == pytest.approx(1.0)


def test_discriminate_identifies_the_true_mechanism():
    result = discriminate(
        [_linear(), _quadratic()], _QuadraticAdapter(),
        {"x": (0.0, 2.0)}, "y", n_candidates=100, n_samples=32,
        max_experiments=4, rng=np.random.default_rng(0))
    assert result.winner_id == "quadratic"
    assert result.stopped_because == "posterior_reached"
    assert result.experiments
    assert result.posterior["quadratic"] > 0.95
    assert all(0.0 <= experiment.point["x"] <= 2.0
               for experiment in result.experiments)


def test_observe_point_returns_none_without_a_nearby_observation():
    class _FarAdapter:
        can_intervene = False
        is_external = False

        def observe(self, n, rng=None):
            return {"x": np.full(n, 100.0), "y": np.zeros(n)}

        def run(self, point):
            raise RuntimeError("no intervention")

    assert observe_point(
        _FarAdapter(), {"x": 0.0}, "y", rng=np.random.default_rng(0)) is None


def test_validity_boundary_search_finds_declared_edges():
    boundary = search_validity_boundary(
        _linear(), _LinearAdapter(), "x", "y", {"x": (0.0, 2.0)},
        n_points=9, rng=np.random.default_rng(0))
    assert boundary.low_valid == pytest.approx(0.0)
    assert boundary.high_valid == pytest.approx(2.0)
    assert any(probe.valid is False for probe in boundary.probes)


def test_validity_boundary_search_detects_a_narrower_true_region():
    boundary = search_validity_boundary(
        _linear(), _ClippedAdapter(), "x", "y", {"x": (0.0, 2.0)},
        n_points=9, rng=np.random.default_rng(0))
    assert boundary.high_valid is not None
    assert boundary.high_valid < 2.0
    assert boundary.high_valid <= 1.1
    assert any(probe.valid is False for probe in boundary.probes)


def test_agenda_requests_discrimination_for_competing_mechanisms():
    network = MechanismNetwork()
    network.add(_linear())
    network.add(_quadratic())
    questions = ResearchAgenda(network).questions()
    assert any(question.kind == "discriminate_mechanisms"
               for question in questions)


def test_executor_discriminates_and_records_evidence():
    network = MechanismNetwork()
    linear = _linear()
    quadratic = _quadratic()
    network.add(linear)
    network.add(quadratic)
    memory = MemoryStore()
    memory.put_mechanism(linear, tier=3)
    memory.put_mechanism(quadratic, tier=3)
    executor = ResearchExecutor(network, memory, _QuadraticAdapter())
    outcome = executor.execute(ResearchQuestion(
        "discriminate_mechanisms", "linear|quadratic", 0.82, "",
        {"output": "y", "shared_inputs": ["x"]}))
    assert outcome.status == "completed"
    assert outcome.details["winner_id"] == "quadratic"
    assert linear.counter_evidence
    assert any("discriminated against" in limitation
               for limitation in linear.limitations)
    assert outcome.evidence_id is not None
    evidence = memory.get_evidence(outcome.evidence_id)
    assert evidence.context["source"] == "discrimination"


def test_executor_blocks_discrimination_without_an_adapter():
    network = MechanismNetwork()
    network.add(_linear())
    network.add(_quadratic())
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, adapter=None)
    outcome = executor.execute(ResearchQuestion(
        "discriminate_mechanisms", "linear|quadratic", 0.82, "",
        {"output": "y"}))
    assert outcome.status == "blocked"
