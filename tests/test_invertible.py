import numpy as np
import pytest

from nia.causal import (
    CausalGraph,
    InvertibleSCM,
    fit_invertible_scm,
    latent_confounder_sensitivity,
)
from nia.expression import Binary, Const, Unary, Var


def _multiplicative_scm() -> InvertibleSCM:
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    return InvertibleSCM(
        graph,
        {
            "X": Unary("exp", Var("U")),
            "Y": Binary(
                "mul",
                Unary("exp", Binary("mul", Const(0.5), Var("X"))),
                Unary("exp", Var("U")),
            ),
        },
        {"X": 0.3, "Y": 0.1},
    )


def test_nonadditive_sample_and_do():
    scm = _multiplicative_scm()
    data = scm.sample(4000, np.random.default_rng(0))
    assert data["X"].shape == (4000,)
    assert data["Y"].shape == (4000,)
    mean = scm.interventional_mean(
        {"X": 1.0}, n_samples=20000, rng=np.random.default_rng(1))
    assert mean["X"] == pytest.approx(1.0, abs=1e-9)
    assert mean["Y"] == pytest.approx(np.exp(0.5) * np.exp(0.005), abs=0.02)


def test_exact_abduction_inverts_a_nonadditive_equation():
    scm = _multiplicative_scm()
    noise = scm.abduct_exact({"X": 0.5, "Y": 2.0})
    assert noise["X"] == pytest.approx(np.log(0.5), abs=1e-8)
    assert noise["Y"] == pytest.approx(np.log(2.0) - 0.25, abs=1e-8)


def test_exact_counterfactual_preserves_the_recovered_noise():
    scm = _multiplicative_scm()
    result = scm.counterfactual_distribution(
        {"X": 0.5, "Y": 2.0}, {"X": 1.0})
    mean = result.mean()
    expected = np.exp(0.5) * np.exp(np.log(2.0) - 0.25)
    assert mean["Y"] == pytest.approx(expected, abs=1e-8)
    assert result.effective_sample_size == 1.0


def test_mcmc_abduction_reports_acceptance_and_ess():
    scm = _multiplicative_scm()
    result = scm.mcmc_abduction(
        {"Y": 2.0}, n_samples=2000, burn_in=500,
        rng=np.random.default_rng(2))
    assert 0.0 < result.acceptance_rate <= 1.0
    assert result.effective_sample_size > 1.0
    assert result.noise_samples["X"].shape == (2000,)
    summary = result.summary()
    assert summary["samples"] == 2000


def test_partial_counterfactual_uses_the_mcmc_posterior():
    scm = _multiplicative_scm()
    result = scm.counterfactual_distribution(
        {"Y": 2.0}, {"X": 1.0}, n_samples=1500, burn_in=300,
        rng=np.random.default_rng(3))
    mean = result.mean()
    assert np.isfinite(mean["Y"])
    assert result.distribution.samples().shape[1] == 2


def test_latent_confounder_sensitivity_recovers_known_bias():
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    scm = InvertibleSCM(
        graph,
        {
            "X": Var("U"),
            "Y": Binary("add", Binary("mul", Const(2.0), Var("X")),
                        Var("U")),
        },
        {"X": 1.0, "Y": 0.1},
    )
    report = latent_confounder_sensitivity(
        scm, "X", "Y", deltas=(0.0, 1.0), gammas=(0.0, 1.0),
        n_samples=2000, rng=np.random.default_rng(4))
    assert report.points
    zero = next(point for point in report.points
                if point.delta == 0.0 and point.gamma == 0.0)
    assert abs(zero.bias) < 0.05
    strong = next(point for point in report.points
                  if point.delta == 1.0 and point.gamma == 1.0)
    assert strong.bias == pytest.approx(0.5, abs=0.05)
    assert report.max_abs_bias == pytest.approx(0.5, abs=0.05)
    assert report.bias_lower <= report.bias_upper


def test_fit_invertible_scm_recovers_multiplicative_intervention():
    rng = np.random.default_rng(5)
    true = _multiplicative_scm()
    data = true.sample(4000, rng)
    fitted = fit_invertible_scm(data, true.graph, noise_kind="multiplicative")
    truth = true.interventional_mean(
        {"X": 1.0}, n_samples=20000, rng=np.random.default_rng(6))
    estimate = fitted.interventional_mean(
        {"X": 1.0}, n_samples=20000, rng=np.random.default_rng(6))
    assert abs(estimate["Y"] - truth["Y"]) < 0.05
    assert fitted.noise_sd["Y"] == pytest.approx(0.1, abs=0.03)


def test_invertible_serialisation_roundtrip():
    scm = _multiplicative_scm()
    restored = InvertibleSCM.from_dict(scm.to_dict())
    first = scm.sample(200, np.random.default_rng(7))
    second = restored.sample(200, np.random.default_rng(7))
    assert np.allclose(first["X"], second["X"])
    assert np.allclose(first["Y"], second["Y"])


def test_invertible_validation_rejects_unknown_symbols_and_nonmonotone_noise():
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    with pytest.raises(ValueError):
        InvertibleSCM(graph, {"X": Var("U"), "Y": Var("Z")},
                      {"X": 1.0, "Y": 0.1})
    with pytest.raises(ValueError):
        InvertibleSCM(graph, {"X": Var("U"), "Y": Var("U")},
                      {"X": 1.0})
    nonmonotone = InvertibleSCM(
        CausalGraph(["X", "Y"], {("X", "Y")}),
        {
            "X": Var("U"),
            "Y": Binary("pow", Var("U"), Const(2.0)),
        },
        {"X": 1.0, "Y": 1.0},
    )
    with pytest.raises(ValueError):
        nonmonotone.abduct_exact({"X": 0.0, "Y": -1.0})
