import pytest

from nia.core import (
    Entity, Law, Mechanism, Prediction, Property, ValidityCondition,
)
from nia.core.network import MechanismNetwork, causal_motifs
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _collider(product: bool = True, out: str = "C") -> Mechanism:
    if product:
        expr = Binary("mul", Param("a"), Binary("mul", Var("A"), Var("B")))
        form = "product_law"
    else:
        expr = Binary("mul", Param("a"), Binary("div", Var("A"), Var("B")))
        form = "ratio_law"
    law = Law("law", ["A", "B"], [out], {out: expr},
              {"a": Gaussian([1.0], [[0.01]])}, form=form)
    return Mechanism(id="m_" + form, name=form, domain="d",
                     entities=[Entity("A"), Entity("B"), Entity(out)],
                     laws=[law], causal_edges=[("A", out), ("B", out)])


def test_motifs_classify_collider():
    motifs = causal_motifs(_collider())
    assert any(m["kind"] == "collider" for m in motifs)


def test_shared_structure_across_mechanisms():
    a = _collider(product=True)
    b = _collider(product=True)
    b.id = "other"
    b.domain = "other"
    net = MechanismNetwork()
    net.add(a)
    net.add(b)
    shared = net.find_shared_structure(a.id, b.id)
    assert "product_law" in shared.common_law_forms
    assert shared.score > 0.9


def test_compose_and_dependency_closure():
    a = _collider(product=True)
    b = _collider(product=False, out="D")
    b.id = "ratio"
    net = MechanismNetwork()
    net.add(a)
    net.add(b)
    composite = net.compose("both", "both", [a.id, b.id])
    assert composite.id in net
    assert net.dependency_closure("both") == {"both", a.id, b.id}


def test_compose_rejects_duplicate_outputs():
    a = _collider(product=True)
    b = _collider(product=True)
    b.id = "dup"
    net = MechanismNetwork()
    net.add(a)
    net.add(b)
    with pytest.raises(ValueError):
        net.compose("bad", "bad", [a.id, b.id])


def _part(mid: str, out: str, math: str, init: float, boundary: float,
          prediction: Prediction, counter: str, limitation: str,
          property_: Property) -> Mechanism:
    return Mechanism(
        id=mid, name=mid, domain="part", description=math,
        entities=[Entity("x", {"p": property_}), Entity(out)],
        laws=[Law("law_" + mid, ["x"], [out], {out: Var("x")})],
        causal_edges=[("x", out)], math_description=math,
        initial_conditions={"x": init}, boundary_conditions={out: boundary},
        validity_conditions=[ValidityCondition.positive("x")],
        predictions=[prediction], counter_evidence=[counter],
        limitations=[limitation],
    )


def test_compose_preserves_all_mechanism_parts():
    p1 = Property("p", "m", Gaussian([1.0], [[0.1]]))
    p2 = Property("p", "m", Gaussian([1.0], [[0.1]]))
    a = _part("a", "y", "y=x", 1.0, 0.0,
              Prediction("p", {"x": 1.0}, {"y": 1.0}, {"y": (0.0, 2.0)}), "c1", "l1", p1)
    b = _part("b", "z", "z=x", 1.0, 0.0,
              Prediction("q", {"x": 2.0}, {"z": 2.0}, {"z": (0.0, 3.0)}), "c2", "l2", p2)
    net = MechanismNetwork()
    net.add(a)
    net.add(b)
    composite = net.compose("both", "both", [a.id, b.id])
    assert composite.math_description == "y=x ; z=x"
    assert composite.initial_conditions == {"x": 1.0}
    assert composite.boundary_conditions == {"y": 0.0, "z": 0.0}
    assert len(composite.predictions) == 2
    assert composite.counter_evidence == ["c1", "c2"]
    assert composite.limitations == ["l1", "l2"]
    assert len(composite.validity_conditions) == 1
    assert composite.validate() == []


def test_compose_rejects_conflicting_conditions():
    prop = Property("p", "m", Gaussian([1.0], [[0.1]]))
    a = _part("a", "y", "y=x", 1.0, 0.0,
              Prediction("p", {"x": 1.0}, {"y": 1.0}, {"y": (0.0, 2.0)}), "c1", "l1", prop)
    b = _part("b", "z", "z=x", 9.0, 0.0,
              Prediction("q", {"x": 2.0}, {"z": 2.0}, {"z": (0.0, 3.0)}), "c2", "l2", prop)
    net = MechanismNetwork()
    net.add(a)
    net.add(b)
    with pytest.raises(ValueError):
        net.compose("both", "both", [a.id, b.id])


def test_compose_rejects_duplicate_part_ids():
    a = _collider(product=True)
    net = MechanismNetwork()
    net.add(a)
    with pytest.raises(ValueError):
        net.compose("bad", "bad", [a.id, a.id])


def test_remove_cleans_composition_edges():
    a = _collider(product=True)
    net = MechanismNetwork()
    net.add(a)
    net.remove(a.id)
    assert a.id not in net
