from nia.consistency import (
    QuantityClaim,
    check_claims,
    check_mechanisms,
    check_prediction_agreement,
)
from nia.core import Entity, Law, Mechanism
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def test_consistent_claims_pass():
    claims = [QuantityClaim("m1", "g", Gaussian([9.81], [[0.01]])),
              QuantityClaim("m2", "g", Gaussian([9.80], [[0.01]]))]
    report = check_claims(claims)
    assert report.is_consistent
    assert report.penalty() == 0.0


def test_conflicting_claims_detected():
    claims = [QuantityClaim("m1", "g", Gaussian([9.81], [[0.01]])),
              QuantityClaim("m2", "g", Gaussian([1.62], [[0.01]]))]
    report = check_claims(claims)
    assert not report.is_consistent
    assert report.conflicts[0].z_score > 3
    assert report.penalty() > 0


def _law_mechanism(mid: str, k: float) -> Mechanism:
    law = Law("l", ["x"], ["y"], {"y": Binary("mul", Param("k"), Var("x"))},
              {"k": Gaussian([k], [[0.01]])})
    return Mechanism(id=mid, name=mid, domain="d", entities=[Entity("x"), Entity("y")],
                     laws=[law], causal_edges=[("x", "y")])


def test_check_mechanisms_uses_canonical_names():
    a = _law_mechanism("a", 2.0)
    b = _law_mechanism("b", 2.01)
    report = check_mechanisms([a, b])
    assert report.is_consistent


def test_check_mechanisms_does_not_conflate_same_named_parameters_across_laws():
    law_a = Law("law_a", ["x"], ["y"],
                {"y": Binary("mul", Param("p0"), Var("x"))},
                {"p0": Gaussian([2.0], [[0.01]])})
    law_b = Law("law_b", ["x"], ["z"],
                {"z": Binary("mul", Param("p0"), Var("x"))},
                {"p0": Gaussian([50.0], [[0.01]])})
    mechanism = Mechanism(
        id="m", name="m", domain="d",
        entities=[Entity("x"), Entity("y"), Entity("z")],
        laws=[law_a, law_b], causal_edges=[("x", "y"), ("x", "z")])
    report = check_mechanisms([mechanism])
    assert report.is_consistent


def test_prediction_agreement():
    a = _law_mechanism("a", 2.0)
    b = _law_mechanism("b", 2.0)
    c = _law_mechanism("c", 5.0)
    assert check_prediction_agreement(a, b, {"x": 1.0}).is_consistent
    assert not check_prediction_agreement(a, c, {"x": 1.0}).is_consistent


def test_mechanism_unit_consistency():
    from nia.consistency import check_mechanism_units

    law = Law("ideal_gas", ["T", "V"], ["P"],
              {"P": Binary("mul", Param("k"), Binary("div", Var("T"), Var("V")))},
              {"k": Gaussian([8.314], [[0.01]])})
    mechanism = Mechanism(
        id="gas", name="gas", domain="thermodynamics",
        entities=[Entity("T"), Entity("V"), Entity("P")],
        laws=[law], causal_edges=[("T", "P"), ("V", "P")],
        unit_map={"T": "K", "V": "m^3", "P": "Pa", "k": "J/K"})
    report = check_mechanism_units([mechanism])
    assert report.is_consistent
    assert report.checked_laws == 1

    mechanism.unit_map["V"] = "m"
    report = check_mechanism_units([mechanism])
    assert not report.is_consistent
    assert any(f.kind == "unit_mismatch" for f in report.findings)

    del mechanism.unit_map["k"]
    report = check_mechanism_units([mechanism])
    assert any(f.kind == "missing_units" for f in report.findings)
