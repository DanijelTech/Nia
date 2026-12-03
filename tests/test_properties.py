"""Property-based invariants for the NIA core.

These tests use Hypothesis to search a wide input space for violations of the
four invariants required by Phase 0: mechanism round-trips, exact
counterfactual interventions, exact distribution serialisation, and
d-separation on the canonical three-node motifs.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from nia.causal import CausalGraph, LinearGaussianSCM
from nia.core import Entity, Law, Mechanism
from nia.expression import Binary, Param, Var
from nia.serialization import dist_from_dict, dist_to_dict
from nia.uncertainty import Empirical, Gaussian

_FINITE = st.floats(min_value=-100.0, max_value=100.0,
                    allow_nan=False, allow_infinity=False)
_POSITIVE = st.floats(min_value=1e-6, max_value=1e3,
                      allow_nan=False, allow_infinity=False)
_NOISE = st.floats(min_value=1e-3, max_value=1e3,
                   allow_nan=False, allow_infinity=False)
_SETTINGS = settings(max_examples=50, deadline=None)


@_SETTINGS
@given(a=_FINITE, b=_FINITE, variance=_POSITIVE, x=_FINITE)
def test_mechanism_roundtrip_is_executable(
    a: float, b: float, variance: float, x: float
) -> None:
    law = Law(
        "linear", ["x"], ["y"],
        {"y": Binary("add", Binary("mul", Param("a"), Var("x")), Param("b"))},
        {"a": Gaussian([a], [[variance]]), "b": Gaussian([b], [[variance]])},
    )
    mechanism = Mechanism(
        id="m", name="m", domain="property",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
    )
    restored = Mechanism.from_dict(mechanism.to_dict())
    assert restored.validate() == []
    assert restored.predict({"x": x}).values["y"] == pytest.approx(
        mechanism.predict({"x": x}).values["y"], rel=1e-9, abs=1e-9)


@_SETTINGS
@given(
    weight=_FINITE,
    noise_x=_NOISE,
    noise_y=_NOISE,
    intercept_x=_FINITE,
    intercept_y=_FINITE,
    evidence_x=_FINITE,
    target_y=_FINITE,
)
def test_scm_counterfactual_intervention_is_exact(
    weight: float,
    noise_x: float,
    noise_y: float,
    intercept_x: float,
    intercept_y: float,
    evidence_x: float,
    target_y: float,
) -> None:
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    scm = LinearGaussianSCM(
        graph,
        weights={("X", "Y"): weight},
        noise_sd={"X": noise_x, "Y": noise_y},
        intercepts={"X": intercept_x, "Y": intercept_y},
    )
    point = scm.counterfactual_point({"X": evidence_x}, {"Y": target_y})
    assert point["Y"] == pytest.approx(target_y, abs=1e-9)
    # Intervening on Y cannot change its non-descendant X.
    assert point["X"] == pytest.approx(evidence_x, abs=1e-9)
    assert scm.interventional_distribution({"Y": target_y}).mean()[1] == pytest.approx(
        target_y, abs=1e-9)


@_SETTINGS
@given(mean=st.lists(_FINITE, min_size=2, max_size=2),
       a=_FINITE, b=_FINITE, jitter=_POSITIVE)
def test_gaussian_serialisation_is_exact(
    mean: list[float], a: float, b: float, jitter: float
) -> None:
    cov = np.array([[a * a + jitter, a * b], [a * b, b * b + jitter]])
    original = Gaussian(mean, cov)
    restored = dist_from_dict(dist_to_dict(original))
    assert isinstance(restored, Gaussian)
    assert np.allclose(restored.mean(), original.mean())
    assert np.allclose(restored.covariance(), original.covariance())


@_SETTINGS
@given(samples=st.lists(st.lists(_FINITE, min_size=2, max_size=2),
                        min_size=2, max_size=5))
def test_empirical_serialisation_is_exact(samples: list[list[float]]) -> None:
    weights = np.arange(1.0, len(samples) + 1.0)
    original = Empirical(np.asarray(samples), weights)
    restored = dist_from_dict(dist_to_dict(original))
    assert isinstance(restored, Empirical)
    assert np.allclose(restored.samples(), original.samples())
    assert np.allclose(restored.weights(), original.weights())


@_SETTINGS
@given(motif=st.sampled_from(["chain", "fork", "collider"]))
def test_d_separation_on_canonical_motifs(motif: str) -> None:
    if motif == "chain":
        graph = CausalGraph(["X", "Y", "Z"], {("X", "Y"), ("Y", "Z")})
        assert graph.d_separated("X", "Z", {"Y"})
        assert not graph.d_separated("X", "Z", set())
    elif motif == "fork":
        graph = CausalGraph(["X", "Y", "Z"], {("Y", "X"), ("Y", "Z")})
        assert graph.d_separated("X", "Z", {"Y"})
        assert not graph.d_separated("X", "Z", set())
    else:
        graph = CausalGraph(["X", "Y", "Z"], {("X", "Z"), ("Y", "Z")})
        assert graph.d_separated("X", "Y", set())
        assert not graph.d_separated("X", "Y", {"Z"})
