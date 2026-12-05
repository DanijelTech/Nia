import numpy as np
import pytest

from nia.metacognition import CompetenceModel, Regime


def _regime(linearity: float = 0.95, n_rows: int = 100,
            target: str = "y") -> Regime:
    return Regime(
        domain="toy", target=target, n_rows=n_rows, n_inputs=1,
        linearity=linearity, positivity=0.8, target_variation=0.4,
        max_abs_correlation=0.9, missing_fraction=0.0)


def test_regime_from_data_measures_linearity_and_variation():
    x = np.linspace(0.0, 5.0, 100)
    data = {"x": x, "y": 2.0 * x}
    regime = Regime.from_data(data, "y")
    assert regime.n_rows == 100
    assert regime.n_inputs == 1
    assert regime.linearity == pytest.approx(1.0, abs=1e-6)
    assert regime.max_abs_correlation == pytest.approx(1.0, abs=1e-6)
    assert regime.positivity == pytest.approx(0.99)
    assert regime.missing_fraction == 0.0


def test_regime_from_data_counts_missing_values():
    x = np.linspace(0.0, 5.0, 10)
    y = 2.0 * x
    y[0] = np.nan
    regime = Regime.from_data({"x": x, "y": y}, "y")
    assert regime.missing_fraction > 0.0


def test_competence_model_learns_which_operator_fits_which_regime():
    model = CompetenceModel()
    linear = _regime(linearity=0.99)
    nonlinear = _regime(linearity=0.1)
    for _ in range(4):
        model.record("linear", linear, True, 0.98)
        model.record("trig", linear, False, 0.2)
        model.record("linear", nonlinear, False, 0.1)
        model.record("trig", nonlinear, True, 0.95)
    linear_prediction = model.predict("linear", linear)
    trig_prediction = model.predict("trig", linear)
    assert linear_prediction.probability > trig_prediction.probability
    assert linear_prediction.recommendation == "exploit"
    nonlinear_prediction = model.predict("trig", nonlinear)
    assert nonlinear_prediction.probability > model.predict(
        "linear", nonlinear).probability
    report = model.report(linear)
    assert report["best"]["operator"] == "linear"
    assert len(report["predictions"]) == 2


def test_competence_model_explores_an_unseen_operator():
    model = CompetenceModel()
    model.record("linear", _regime(), True, 0.95)
    prediction = model.predict("unknown_operator", _regime())
    assert prediction.probability == pytest.approx(0.5)
    assert prediction.recommendation == "explore"
    assert prediction.effective_samples == 0.0


def test_competence_model_is_bounded_and_serialises():
    model = CompetenceModel(max_records=2)
    for quality in (0.1, 0.5, 0.9):
        model.record("linear", _regime(), quality > 0.5, quality)
    assert len(model.records) == 2
    restored = CompetenceModel.from_dict(model.to_dict())
    assert len(restored.records) == 2
    assert restored.summary()["linear"]["attempts"] == 2
