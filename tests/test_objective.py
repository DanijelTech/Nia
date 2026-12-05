import numpy as np
import pytest

from nia.causal import CausalGraph, LinearGaussianSCM
from nia.consistency import ConsistencyReport
from nia.core import Entity, Law, Mechanism
from nia.expression import Binary, Param, Var
from nia.metacognition import gaussian_calibration_report
from nia.optimize import (
    NIAObjective,
    ObjectiveTerms,
    ObjectiveWeights,
    counterfactual_prediction_error,
    evaluate_model,
    mechanism_intervention_error,
    normalized_rmse,
    structural_hamming_distance,
)
from nia.uncertainty import Gaussian


def test_score_is_weighted_sum():
    w = ObjectiveWeights(complexity=0.5, prediction=1.0, causal=1.0, transfer=1.0,
                         intervention=1.0, inconsistency=1.0, uncertainty=1.0,
                         exploration=1.0, explanatory_depth=1.0,
                         prediction_understanding_discount=0.0)
    terms = ObjectiveTerms(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                           explanatory_depth=1.0)
    result = NIAObjective(w).score(terms)
    assert result.total == pytest.approx(7.5)
    assert result.contributions["complexity"] == 0.5
    assert result.contributions["prediction"] == pytest.approx(1.0)
    assert result.contributions["explanatory_depth"] == pytest.approx(0.0)


def test_normalized_rmse_and_shd():
    y = np.array([1.0, 2.0, 3.0])
    assert normalized_rmse(y, y) == 0.0
    g1 = CausalGraph(["A", "B"], {("A", "B")})
    g2 = CausalGraph(["A", "B"], {("B", "A")})
    assert structural_hamming_distance(g1, g2) == 1.0
    assert structural_hamming_distance(g1, g1) == 0.0


def _scm(weight: float) -> LinearGaussianSCM:
    g = CausalGraph(["X", "Y"], {("X", "Y")})
    return LinearGaussianSCM(g, {("X", "Y"): weight}, {"X": 1.0, "Y": 0.5})


def _mechanism(k: float = 2.0) -> Mechanism:
    law = Law("l", ["X"], ["Y"], {"Y": Binary("mul", Param("a"), Var("X"))},
              {"a": Gaussian([k], [[0.01]])})
    return Mechanism(id="m", name="m", domain="d",
                     entities=[Entity("X"), Entity("Y")], laws=[law],
                     causal_edges=[("X", "Y")])


def test_counterfactual_prediction_error():
    true = _scm(2.0)
    same = _scm(2.0)
    wrong = _scm(3.0)
    err_same = counterfactual_prediction_error(
        true, same, {"X": 0.5}, {"X": 1.0}, ["Y"])
    err_wrong = counterfactual_prediction_error(
        true, wrong, {"X": 0.5}, {"X": 1.0}, ["Y"])
    assert err_same == pytest.approx(0.0, abs=1e-9)
    assert err_wrong > 0.1


def test_mechanism_intervention_error():
    class Box:
        inputs = ["X"]
        output = "Y"
        bounds = {"X": (0.0, 10.0)}

    true = _mechanism(2.0)
    same = _mechanism(2.0)
    wrong = _mechanism(3.0)
    err_same = mechanism_intervention_error(true, same, Box, {"X": 5.0}, ["Y"], n_samples=50,
                                            rng=np.random.default_rng(0))
    err_wrong = mechanism_intervention_error(true, wrong, Box, {"X": 5.0}, ["Y"], n_samples=50,
                                             rng=np.random.default_rng(0))
    assert err_same == pytest.approx(0.0, abs=1e-9)
    assert err_wrong > 0.1


def test_evaluate_model_all_terms():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 300)
    y = 2.0 * x + rng.normal(0, 0.2, 300)
    holdout = {"X": x, "Y": y}
    transfer = {"X": rng.uniform(0, 10, 100)}
    transfer["Y"] = 2.0 * transfer["X"] + rng.normal(0, 0.2, 100)
    mechanism = _mechanism(2.0)
    true_scm = _scm(2.0)
    candidate_scm = _scm(2.0)
    pred = 2.0 * x
    calibration = gaussian_calibration_report(y, pred, np.full_like(y, 0.2))
    result = evaluate_model(
        mechanism, holdout=holdout, output="Y",
        true_graph=CausalGraph(["X", "Y"], {("X", "Y")}),
        estimated_graph=CausalGraph(["X", "Y"], {("X", "Y")}),
        transfer_data=transfer, transfer_output="Y",
        true_scm=true_scm, candidate_scm=candidate_scm,
        interventions={"X": 5.0}, query_vars=["Y"],
        consistency=ConsistencyReport([], 0, 0),
        calibration=calibration, exploration_error=0.1,
        support_sources={"intervention", "transfer"})
    assert result.terms.prediction < 0.05
    assert result.terms.causal == 0.0
    assert result.terms.transfer < 0.05
    assert result.terms.intervention == pytest.approx(0.0, abs=1e-9)
    assert result.terms.exploration == 0.1
    assert result.terms.explanatory_depth == pytest.approx(0.75)
    assert result.contributions["explanatory_depth"] == pytest.approx(0.375)
    assert result.total > 0


def test_explanatory_depth_penalizes_prediction_only_models():
    terms_only = ObjectiveTerms(0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                explanatory_depth=0.0)
    terms_deep = ObjectiveTerms(0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                explanatory_depth=0.75)
    objective = NIAObjective()
    assert objective.score(terms_deep).total < objective.score(terms_only).total
    with pytest.raises(ValueError):
        objective.score(ObjectiveTerms(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                       explanatory_depth=1.5))


def test_default_weights_put_understanding_above_prediction():
    weights = ObjectiveWeights()
    assert weights.causal > weights.prediction
    assert weights.intervention > weights.prediction
    assert weights.transfer > weights.prediction
    assert weights.inconsistency > weights.prediction
    assert weights.explanatory_depth > weights.prediction
    assert weights.prediction_understanding_discount >= 0.5
