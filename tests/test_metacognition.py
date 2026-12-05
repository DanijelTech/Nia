import pytest
import numpy as np

from nia.core.evidence import Evidence
from nia.core.mechanism import (
    Entity, Law, Mechanism, Prediction, ValidityCondition,
)
from nia.core.network import MechanismNetwork
from nia.exploration import GaussianHypothesis, HypothesisSet
from nia.expression import Binary, Param, Var
from nia.memory import MemoryStore
from nia.metacognition import (
    NoveltyDetector,
    SelfModel,
    SplitConformal,
    UnknownDetector,
    assess,
    assess_understanding,
    explanatory_depth,
    conflicting_explanations,
    expected_calibration_error,
    gaussian_calibration_report,
)
from nia.models import BayesianLinearRegression
from nia.uncertainty import Gaussian


def _supported_mechanism(mechanism_id: str) -> Mechanism:
    law = Law(
        "toy_law", ["x"], ["y"],
        {"y": Binary("mul", Param("a"), Var("x"))},
        {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id=mechanism_id, name=mechanism_id, domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[law], causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])
    mechanism.predictions.append(Prediction(
        "prediction at x=1", {"x": 1.0}, {"y": 2.0}, {"y": (1.0, 3.0)},
        status="supported"))
    return mechanism


def test_understanding_assessment_separates_prediction_from_causation():
    network = MechanismNetwork()
    memory = MemoryStore()
    observed = _supported_mechanism("observed")
    observed.evidence_ids.append("obs_ev")
    memory.put_evidence(Evidence(
        id="obs_ev", source="test", description="observation",
        data={"x": np.array([1.0])},
        context={"source": "nearest observation"}))
    network.add(observed)
    memory.put_mechanism(observed, tier=3)

    interventional = _supported_mechanism("interventional")
    interventional.evidence_ids.append("int_ev")
    memory.put_evidence(Evidence(
        id="int_ev", source="test", description="intervention",
        data={"x": np.array([1.0])}, context={"source": "intervention"}))
    network.add(interventional)
    memory.put_mechanism(interventional, tier=3)

    assessment = assess_understanding(network, memory)
    assert assessment.mechanisms == 2
    assert assessment.with_interventional_support == 1
    assert assessment.with_causal_support == 1
    assert assessment.prediction_only == 1
    assert 0.0 < assessment.understanding_score < 1.0


def test_self_model_reports_failed_and_untested_mechanisms():
    network = MechanismNetwork()
    memory = MemoryStore()
    failed = _supported_mechanism("failed")
    failed.predictions[0].status = "refuted"
    untested = _supported_mechanism("untested")
    untested.predictions.clear()
    for mechanism in (failed, untested):
        network.add(mechanism)
        memory.put_mechanism(mechanism, tier=3)
    model = SelfModel()
    model.update(network, memory)
    assert "failed" in model.failed_predictions
    assert "untested" in model.untested_mechanisms
    assert any(gap["kind"] == "no_evidence" for gap in model.gaps())


def test_unknown_detector_classifies_known_uncertain_and_unknown():
    rng = np.random.default_rng(0)
    train = rng.normal(0.0, 1.0, (200, 2))
    detector = UnknownDetector(alpha=0.01, epistemic_threshold=1.0).fit(train)
    regions = detector.detect(
        np.array([[0.0, 0.0], [100.0, 100.0]]),
        predictive_sd=np.array([0.1, 0.1]))
    assert [region.status for region in regions] == ["known", "unknown"]
    uncertain = detector.detect(
        np.array([[0.0, 0.0]]), predictive_sd=np.array([5.0]))
    assert uncertain[0].status == "uncertain"


def test_gaussian_calibration_report_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 5000)
    pred = np.zeros_like(y)
    std = np.ones_like(y)
    report = gaussian_calibration_report(y, pred, std)
    assert abs(report.empirical_coverage[-1] - 0.95) < 0.02
    assert report.ece < 0.03


def test_expected_calibration_error_is_zero_for_perfect_confidence():
    confidences = np.array([0.0, 0.0, 1.0, 1.0])
    correct = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(confidences, correct) == 0.0
    assert expected_calibration_error(np.array([0.9]), np.array([0.0])) > 0.0
    assert expected_calibration_error(np.array([0.0]), np.array([1.0])) == 1.0


def test_split_conformal_requires_calibration():
    conformal = SplitConformal()
    try:
        conformal.quantile(0.9)
    except ValueError:
        pass
    else:
        raise AssertionError("quantile() must reject uncalibrated state")


def test_split_conformal_coverage_guarantee():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 2000)
    pred = np.zeros_like(y)
    conformal = SplitConformal().calibrate(y[:1000], pred[:1000])
    coverage = conformal.empirical_coverage(y[1000:], pred[1000:], 0.9)
    assert 0.87 <= coverage <= 0.93


def test_novelty_detector_flags_out_of_distribution():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, size=(500, 2))
    detector = NoveltyDetector(0.01).fit(reference)
    assert not detector.is_novel(np.array([[0.1, -0.1]]))[0]
    assert detector.is_novel(np.array([[20.0, 20.0]]))[0]


def test_novelty_detector_supports_one_dimension():
    reference = np.arange(20.0).reshape(-1, 1)
    detector = NoveltyDetector(0.01).fit(reference)
    assert detector.score(np.array([[10.0]])).shape == (1,)
    assert detector.p_value(np.array([[10.0]])).shape == (1,)
    assert detector.is_novel(np.array([[1000.0]]))[0]


def test_assess_statuses():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(200), rng.normal(size=200)])
    y = x @ np.array([1.0, 2.0]) + rng.normal(0, 0.5, 200)
    model = BayesianLinearRegression(2, noise_var=0.25).fit(x, y)
    detector = NoveltyDetector(0.01).fit(x)
    assert assess(model, x[:1], detector).status == "known"
    assert assess(model, np.array([[1.0, 40.0]]), detector).status == "unknown"


def test_conflicting_explanations():
    a = GaussianHypothesis("a", lambda x: (np.zeros(x.shape[0]), np.ones(x.shape[0])))
    b = GaussianHypothesis("b", lambda x: (np.zeros(x.shape[0]), np.ones(x.shape[0])))
    hs = HypothesisSet([a, b])
    conflicts = conflicting_explanations(hs, np.array([[0.0]]), np.array([0.0]))
    assert len(conflicts) == 2


def test_self_model_reports_prediction_only_and_depth_is_zero():
    network = MechanismNetwork()
    memory = MemoryStore()
    mechanism = _supported_mechanism("prediction_only")
    mechanism.evidence_ids.append("obs")
    network.add(mechanism)
    memory.put_mechanism(mechanism, tier=3)
    memory.put_evidence(Evidence(
        "obs", "observation", "obs", {"x": np.array([1.0])}))
    model = SelfModel()
    model.update(network, memory)
    assert any(gap["kind"] == "prediction_only" for gap in model.gaps())
    assert explanatory_depth(mechanism, memory) == 0.0


def test_explanatory_depth_counts_intervention_transfer_and_derivation():
    network = MechanismNetwork()
    memory = MemoryStore()
    mechanism = _supported_mechanism("deep")
    mechanism.evidence_ids.extend(["intervention_ev", "transfer_ev"])
    mechanism.derived_from = ["parent"]
    mechanism.abstraction_level = 1
    network.add(mechanism)
    memory.put_mechanism(mechanism, tier=3)
    memory.put_evidence(Evidence(
        "intervention_ev", "intervention", "do",
        {"x": np.array([1.0])}, context={"source": "intervention"}))
    memory.put_evidence(Evidence(
        "transfer_ev", "transfer", "transfer",
        {"x": np.array([1.0])}, context={"source": "transfer"}))
    assert explanatory_depth(mechanism, memory) == pytest.approx(0.90)
    assessment = assess_understanding(network, memory)
    assert assessment.with_interventional_support == 1
    assert assessment.with_transfer_support == 1
    assert assessment.prediction_only == 0
