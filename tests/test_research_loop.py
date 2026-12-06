import numpy as np
import pytest

from nia.core import Entity, Law, Mechanism, ValidityCondition
from nia.domains import (
    DarcyDomain, IdealGasDomain, MassActionDomain, OhmDomain, TabularDomain,
)
from nia.expression import Binary, Param, Var
from nia.research import ResearchLoop, falsify, falsify_against_data
from nia.uncertainty import Gaussian


def test_full_loop_on_ideal_gas():
    loop = ResearchLoop(IdealGasDomain(), rng=np.random.default_rng(0))
    result = loop.run()

    names = [step.name for step in result.steps]
    assert names == ["observe", "analyze", "hypothesize", "test_invariance",
                     "plan", "verify", "critique", "update", "generalize",
                     "evaluate", "understanding"]

    mechanism = result.discovered_mechanism
    assert mechanism is not None
    assert mechanism.validate() == []
    law = mechanism.laws[0]
    assert law.form == "ratio_law"
    a = float(law.params["a"].mean()[0])
    assert a == pytest.approx(8.314, rel=0.01)

    assert result.falsification["passed"]
    assert result.objective.terms.prediction < 0.05
    assert result.objective.terms.causal == 0.0
    assert result.objective.terms.intervention < 0.05
    assert result.objective.total < 1.0
    assert "ratio_law" in result.shared_structure["forms"]
    assert result.metacognition["status_counts"]["known"] > 0
    assert result.cross_domain_transfer is not None
    assert result.cross_domain_transfer["transferred"]
    assert result.cross_domain_transfer["transfer_error"] < 0.05

    assert result.understanding is not None
    assert result.understanding["status"] == "not_understood"
    assert "independent_test" in result.understanding["missing"]
    assert mechanism.id in loop.network
    assert loop.memory.get_mechanism(mechanism.id).id == mechanism.id
    assert loop.memory.count_by_tier().get(2, 0) == 0
    train_evidence = loop.memory.get_evidence("ev_ideal_gas_train")
    assert train_evidence.n_observations <= 32
    assert train_evidence.context["n_rows"] == loop.n_train

    update = next(step for step in result.steps if step.name == "update")
    assert update.details["consistency"]["checked_pairs"] >= 1
    assert update.details["consistency"]["checked_predictions"] == 3

    outcome = loop.run_next()
    assert outcome is not None
    assert outcome.status != "blocked"
    assert update.details["consistency"]["is_consistent"]
    generalize = next(step for step in result.steps if step.name == "generalize")
    assert generalize.details["reference_mechanism"] == "gt_ohm"
    assert result.next_question is not None
    assert "kind" in result.next_question


class _IrrelevantInputDomain(TabularDomain):
    """y depends only on x; z is an independent distractor input."""

    def __init__(self) -> None:
        super().__init__(
            name="irrelevant_input", inputs=["x", "z"], output="y",
            bounds={"x": (1.0, 2.0), "z": (0.0, 1.0)}, noise_sd=0.01)

    def _true(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(2.0 * inputs["x"], dtype=float)

    def ground_truth_mechanism(self) -> Mechanism:
        law = Law("true_law", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([2.0], [[1e-6]])}, form="product_law")
        return Mechanism(
            id="gt_irrelevant", name="true law", domain="test",
            entities=[Entity("x"), Entity("y")], laws=[law],
            causal_edges=[("x", "y")],
            validity_conditions=[ValidityCondition.positive("x")])


def test_analyze_parents_are_used_by_hypothesis_generation():
    loop = ResearchLoop(_IrrelevantInputDomain(), rng=np.random.default_rng(0))
    loop.observe()
    loop.analyze()
    analysis = loop._steps[-1].details
    assert analysis["used_parents"] == ["x"]
    loop.hypothesize()
    hypothesis_step = loop._steps[-1].details
    assert hypothesis_step["predictors"] == ["x"]
    assert all(model.expr.variables() <= {"x"} for model in loop._models)


def test_loop_on_ohm_law():
    loop = ResearchLoop(OhmDomain(), rng=np.random.default_rng(1))
    result = loop.run()
    law = result.discovered_mechanism.laws[0]
    assert law.form == "ratio_law"
    a = float(law.params["a"].mean()[0]) if "a" in law.params else 1.0
    assert a == pytest.approx(1.0, rel=0.02)
    assert result.objective.terms.prediction < 0.05
    # The parameter-free V/R law has a different expression shape from the
    # parameterised ideal-gas reference, so no role principle is fabricated.
    assert result.cross_domain_transfer is None

    # The discovered law V/R has no free parameter, so parameter claims alone
    # would be vacuous.  Prediction agreement must still have been checked.
    update = next(step for step in result.steps if step.name == "update")
    assert update.details["consistency"]["checked_pairs"] >= 1
    assert update.details["consistency"]["checked_predictions"] == 3

    outcome = loop.run_next()
    assert outcome is not None
    assert outcome.status != "blocked"
    assert update.details["consistency"]["is_consistent"]
    generalize = next(step for step in result.steps if step.name == "generalize")
    assert generalize.details["reference_mechanism"] == "gt_ideal_gas"


def test_loop_on_mass_action_chemistry():
    loop = ResearchLoop(MassActionDomain(), rng=np.random.default_rng(0))
    result = loop.run()
    mechanism = result.discovered_mechanism
    assert mechanism is not None
    assert mechanism.validate() == []
    law = mechanism.laws[0]
    assert law.form == "product_law"
    rate_constant = float(law.params["a"].mean()[0])
    assert rate_constant == pytest.approx(1.5, rel=0.02)
    assert result.falsification["passed"]
    assert result.objective.terms.prediction < 0.05
    assert result.next_question is not None


def test_loop_on_darcy_geology():
    loop = ResearchLoop(DarcyDomain(), rng=np.random.default_rng(0))
    result = loop.run()
    mechanism = result.discovered_mechanism
    assert mechanism is not None
    assert mechanism.validate() == []
    law = mechanism.laws[0]
    assert law.form == "product_law"
    conductivity = float(law.params["a"].mean()[0])
    assert conductivity == pytest.approx(1.0e-3, rel=0.02)
    assert result.falsification["passed"]
    assert result.objective.terms.prediction < 0.05


def test_falsification_does_not_pass_vacuously():
    domain = IdealGasDomain()
    mechanism = Mechanism(
        id="outside", name="outside", domain="test",
        entities=[Entity("T"), Entity("V"), Entity("P")],
        laws=[Law("law", ["T", "V"], ["P"], {"P": Var("T")})],
        causal_edges=[("T", "P"), ("V", "P")],
        validity_conditions=[ValidityCondition.in_range("T", 10000.0, 20000.0)],
    )
    report = falsify(mechanism, domain, n_candidates=50, rng=np.random.default_rng(0))
    assert not report.passed
    holdout = domain.sample(20, np.random.default_rng(0))
    data_report = falsify_against_data(mechanism, holdout, "P")
    assert not data_report.passed


def test_research_loop_is_single_use():
    loop = ResearchLoop(OhmDomain(), rng=np.random.default_rng(0))
    loop.run()
    with pytest.raises(RuntimeError):
        loop.run()
