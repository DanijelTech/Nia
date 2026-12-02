import pytest

from nia.core import Entity, Law, Mechanism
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


def test_remove_cleans_composition_edges():
    a = _collider(product=True)
    net = MechanismNetwork()
    net.add(a)
    net.remove(a.id)
    assert a.id not in net
