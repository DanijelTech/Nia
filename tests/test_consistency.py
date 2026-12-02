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


def test_prediction_agreement():
    a = _law_mechanism("a", 2.0)
    b = _law_mechanism("b", 2.0)
    c = _law_mechanism("c", 5.0)
    assert check_prediction_agreement(a, b, {"x": 1.0}).is_consistent
    assert not check_prediction_agreement(a, c, {"x": 1.0}).is_consistent
