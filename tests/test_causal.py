import numpy as np
import pytest

from nia.causal import CausalGraph, LinearGaussianSCM, pc_algorithm


def test_cycle_rejected():
    with pytest.raises(ValueError):
        CausalGraph(["A", "B"], {("A", "B"), ("B", "A")})


def test_d_separation_fork_chain_collider():
    fork = CausalGraph(["X", "Y", "Z"], {("Z", "X"), ("Z", "Y")})
    assert not fork.d_separated("X", "Y", set())
    assert fork.d_separated("X", "Y", {"Z"})

    chain = CausalGraph(["X", "Y", "Z"], {("X", "Y"), ("Y", "Z")})
    assert not chain.d_separated("X", "Z", set())
    assert chain.d_separated("X", "Z", {"Y"})

    collider = CausalGraph(["X", "Y", "Z"], {("X", "Z"), ("Y", "Z")})
    assert collider.d_separated("X", "Y", set())
    assert not collider.d_separated("X", "Y", {"Z"})


def test_d_separation_rejects_unknown_nodes():
    g = CausalGraph(["X", "Y"], {("X", "Y")})
    with pytest.raises(KeyError):
        g.d_separated("X", "missing", set())
    with pytest.raises(KeyError):
        g.d_separated("X", "Y", {"missing"})


def test_backdoor_adjustment_set():
    g = CausalGraph(["X", "Y", "U"], {("U", "X"), ("U", "Y"), ("X", "Y")})
    assert g.is_valid_adjustment("X", "Y", {"U"})
    assert not g.is_valid_adjustment("X", "Y", set())
    assert g.minimal_backdoor_set("X", "Y") == {"U"}


def _confounded_scm():
    g = CausalGraph(["X", "M", "Y", "U"], {("U", "X"), ("U", "Y"), ("X", "M"), ("M", "Y")})
    return LinearGaussianSCM(g, {("U", "X"): 0.8, ("U", "Y"): 0.7,
                                 ("X", "M"): 1.0, ("M", "Y"): 1.0},
                             {"U": 1.0, "X": 0.3, "M": 0.3, "Y": 0.3})


def test_total_causal_effect_and_confounding():
    scm = _confounded_scm()
    assert scm.total_causal_effect("X", "Y") == pytest.approx(1.0)
    data = scm.sample(6000, np.random.default_rng(1))
    naive = float(np.cov(data["X"], data["Y"])[0, 1] / np.var(data["X"]))
    adjusted, se = LinearGaussianSCM.adjustment_effect_from_data(data, "X", "Y", {"U"})
    assert naive > 1.5
    assert abs(adjusted - 1.0) < 0.15
    assert se > 0


def test_scm_requires_explicit_weights_and_noise():
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    with pytest.raises(ValueError):
        LinearGaussianSCM(graph, {}, {"X": 1.0, "Y": 1.0})
    with pytest.raises(ValueError):
        LinearGaussianSCM(graph, {("X", "Y"): 1.0}, {"X": 1.0})
    with pytest.raises(ValueError):
        LinearGaussianSCM(graph, {("X", "Y"): 1.0, ("Y", "X"): 1.0},
                          {"X": 1.0, "Y": 1.0})


def test_do_and_counterfactual():
    scm = _confounded_scm()
    inter = scm.interventional_distribution({"M": 1.0})
    idx = scm.graph.nodes.index("M")
    assert inter.mean()[idx] == pytest.approx(1.0)
    cf = scm.counterfactual_distribution({"X": 1.0, "Y": 2.0}, {"M": 5.0})
    assert cf.mean().shape == (4,)
    point = scm.counterfactual_point({"X": 1.0}, {"M": 0.0})
    assert point["M"] == pytest.approx(0.0)


def test_counterfactual_intervention_is_exact_under_evidence():
    scm = _confounded_scm()
    for evidence in ({"X": 1.0, "Y": 2.0}, {"Y": 2.0}):
        point = scm.counterfactual_point(evidence, {"M": 0.0})
        assert point["M"] == pytest.approx(0.0, abs=1e-12)
        point = scm.counterfactual_point(evidence, {"M": 5.0})
        assert point["M"] == pytest.approx(5.0, abs=1e-12)


def test_scm_serialisation():
    scm = _confounded_scm()
    restored = LinearGaussianSCM.from_dict(scm.to_dict())
    assert np.allclose(restored.mean(), scm.mean())


def test_pc_recovers_collider():
    rng = np.random.default_rng(0)
    n = 5000
    a = rng.normal(size=n)
    b = a + rng.normal(size=n)
    d = rng.normal(size=n)
    c = b + d + rng.normal(size=n)
    pdag = pc_algorithm({"A": a, "B": b, "C": c, "D": d}, alpha=0.001)
    assert frozenset(("B", "C")) in pdag.skeleton()
    assert ("B", "C") in pdag.directed
    assert ("D", "C") in pdag.directed
