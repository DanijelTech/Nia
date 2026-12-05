import pytest

from nia.core import (
    Entity, Law, Mechanism, ValidityCondition, causal_pathways,
    explain_contrastive, explain_counterfactual, explain_pathway,
)
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _linear() -> Mechanism:
    return Mechanism(
        id="linear", name="linear", domain="toy",
        entities=[Entity("x"), Entity("z"), Entity("y")],
        laws=[Law("linear", ["x", "z"], ["y"],
                  {"y": Binary("add",
                               Binary("mul", Param("a"), Var("x")),
                               Binary("mul", Param("b"), Var("z")))},
                  {"a": Gaussian([2.0], [[1e-9]]),
                   "b": Gaussian([3.0], [[1e-9]])})],
        causal_edges=[("x", "y"), ("z", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0),
                             ValidityCondition.in_range("z", 0.0, 10.0)])


def _chain() -> Mechanism:
    return Mechanism(
        id="chain", name="chain", domain="toy",
        entities=[Entity("x"), Entity("u"), Entity("z")],
        laws=[Law("first", ["x"], ["u"],
                  {"u": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([2.0], [[1e-9]])}),
              Law("second", ["u"], ["z"],
                  {"z": Binary("mul", Param("b"), Var("u"))},
                  {"b": Gaussian([3.0], [[1e-9]])})],
        causal_edges=[("x", "u"), ("u", "z")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])


def test_contrastive_explanation_identifies_the_changed_input():
    explanation = explain_contrastive(
        _linear(), {"x": 1.0, "z": 2.0}, {"x": 3.0, "z": 2.0}, "y")
    assert explanation.kind == "contrastive"
    assert explanation.contributions
    assert explanation.contributions[0].variable == "x"
    assert explanation.contributions[0].contribution == pytest.approx(4.0)
    assert "x changes" in explanation.text
    assert explanation.to_dict()["contributions"]


def test_counterfactual_explanation_is_labelled():
    explanation = explain_counterfactual(
        _linear(), {"x": 1.0, "z": 2.0}, {"x": 3.0}, "y")
    assert explanation.kind == "counterfactual"
    assert "not an identified SCM" in explanation.text


def test_causal_pathways_and_pathway_explanation():
    paths = causal_pathways(_chain(), "x", "z")
    assert paths == [["x", "u", "z"]]
    explanation = explain_pathway(_chain(), "x", "z", "z")
    assert explanation.kind == "pathway"
    assert explanation.pathways == [["x", "u", "z"]]
    assert "x -> u -> z" in explanation.text
    assert explain_pathway(_chain(), "z", "x").pathways == []


def test_contrastive_explanation_reports_invalid_points():
    explanation = explain_contrastive(
        _linear(), {"x": 1.0, "z": 2.0}, {"x": 100.0, "z": 2.0}, "y")
    assert explanation.notes
    assert any("x in" in note for note in explanation.notes)
