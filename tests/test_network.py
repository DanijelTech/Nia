import numpy as np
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


def test_cross_domain_links_lists_only_different_domains():
    a = _collider(product=True)
    b = _collider(product=True)
    b.id = "other"
    b.domain = "other"
    same = _collider(product=True)
    same.id = "same"
    net = MechanismNetwork()
    net.add(a)
    net.add(b)
    net.add(same)
    links = net.cross_domain_links(threshold=0.5)
    pairs = {(left, right) for left, right, _ in links}
    assert (a.id, b.id) in pairs
    assert (a.id, same.id) not in pairs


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


def _chain_mechanism(mid: str, source: str, target: str) -> Mechanism:
    law = Law("law_" + mid, [source], [target],
              {target: Var(source)})
    return Mechanism(id=mid, name=mid, domain="d",
                     entities=[Entity(source), Entity(target)],
                     laws=[law], causal_edges=[(source, target)],
                     evidence_ids=["ev_" + mid])


def test_replace_versions_and_invalidates_dependents():
    net = MechanismNetwork()
    base = _chain_mechanism("base", "x", "y")
    dependent = _chain_mechanism("dependent", "y", "z")
    net.add(base)
    net.add(dependent)
    replacement = _chain_mechanism("base", "x", "y")
    affected = net.replace("base", replacement, reason="corrected coefficient")
    assert affected == ["dependent"]
    assert net.get("base").status == "active"
    assert replacement.revision == 2
    assert replacement.supersedes == "base"
    assert net.get("dependent").status == "invalidated"
    history = net.history("base")
    assert len(history) == 2
    assert history[0].status == "superseded"
    assert history[1].revision == 2


def test_compose_merges_unit_maps_and_rejects_conflicts():
    a = Mechanism(
        id="a", name="a", domain="d",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("la", ["x"], ["y"], {"y": Var("x")})],
        causal_edges=[("x", "y")],
        unit_map={"x": "m", "y": "m"})
    b = Mechanism(
        id="b", name="b", domain="d",
        entities=[Entity("x"), Entity("z")],
        laws=[Law("lb", ["x"], ["z"], {"z": Var("x")})],
        causal_edges=[("x", "z")],
        unit_map={"x": "m", "z": "m"})
    net = MechanismNetwork()
    net.add(a)
    net.add(b)
    composite = net.compose("both", "both", [a.id, b.id])
    assert composite.unit_map == {"x": "m", "y": "m", "z": "m"}

    b.unit_map = {"x": "s", "z": "s"}
    net.remove("both")
    net.remove("b")
    net.add(b)
    with pytest.raises(ValueError):
        net.compose("bad", "bad", [a.id, b.id])


def test_validate_rejects_unbound_law_symbols():
    law = Law("bad", ["x"], ["y"], {"y": Var("z")})
    mechanism = Mechanism(
        id="bad", name="bad", domain="d",
        entities=[Entity("x"), Entity("y")], laws=[law])
    problems = mechanism.validate()
    assert any("undeclared inputs" in problem for problem in problems)

    unbound = Law("bad2", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))})
    mechanism2 = Mechanism(
        id="bad2", name="bad2", domain="d",
        entities=[Entity("x"), Entity("y")], laws=[unbound])
    assert any("unbound parameters" in problem for problem in mechanism2.validate())


def test_replace_invalidates_dependents_of_the_old_output_set():
    net = MechanismNetwork()
    base = _chain_mechanism("base", "x", "y")
    dependent = _chain_mechanism("dependent", "y", "z")
    net.add(base)
    net.add(dependent)
    replacement = _chain_mechanism("base", "x", "w")
    affected = net.replace("base", replacement, reason="output corrected")
    assert affected == ["dependent"]
    assert net.get("base").status == "active"
    assert net.get("dependent").status == "invalidated"


def test_explain_and_hierarchy():
    net = MechanismNetwork()
    base = _chain_mechanism("base", "x", "y")
    dependent = _chain_mechanism("dependent", "y", "z")
    net.add(base)
    net.add(dependent)
    explanation = net.explain("y")
    assert explanation["producers"] == ["base"]
    assert explanation["dependencies"]["base"] == ["base"]
    assert explanation["evidence"] == ["ev_base"]
    composite = net.compose("both", "both", ["base", "dependent"])
    assert net.hierarchy()["both"] == ["base", "dependent"]
    assert composite.id == "both"


def test_shared_structure_uses_expression_shapes():
    ratio_a = _collider(product=False)
    ratio_b = _collider(product=False)
    ratio_b.id = "ratio_b"
    ratio_b.domain = "other"
    product = _collider(product=True)
    product.id = "product"
    product.domain = "third"
    net = MechanismNetwork()
    net.add(ratio_a)
    net.add(ratio_b)
    net.add(product)
    same = net.find_shared_structure(ratio_a.id, ratio_b.id)
    different = net.find_shared_structure(ratio_a.id, product.id)
    assert same.common_expression_shapes
    assert same.score > different.score
    assert same.score > 0.9


def test_abstract_eliminates_internal_variables():
    from nia.expression import Binary, Param, Var
    from nia.uncertainty import Gaussian

    first = Law("first", ["x"], ["y"],
                {"y": Binary("mul", Param("a"), Var("x"))},
                {"a": Gaussian([2.0], [[0.01]])})
    second = Law("second", ["y"], ["z"],
                 {"z": Binary("mul", Param("b"), Var("y"))},
                 {"b": Gaussian([3.0], [[0.01]])})
    source = Mechanism(
        id="chain", name="chain", domain="d",
        entities=[Entity("x"), Entity("y"), Entity("z")],
        laws=[first, second], causal_edges=[("x", "y"), ("y", "z")],
        unit_map={"x": "m", "y": "m", "z": "m", "a": "1", "b": "1"})
    net = MechanismNetwork()
    net.add(source)
    abstracted = net.abstract("chain", ["x"], ["z"], new_id="chain_io")
    assert abstracted.id == "chain_io"
    assert abstracted.validate() == []
    assert set(abstracted.laws[0].params) == {"a", "b"}
    assert abstracted.predict({"x": 2.0}).values["z"] == pytest.approx(12.0)
    assert abstracted.unit_map == {"x": "m", "z": "m", "a": "1", "b": "1"}
    assert "chain" in net.dependency_closure("chain_io")
    with pytest.raises(KeyError):
        net.abstract("chain", ["x"], ["missing"], new_id="bad")


def test_cross_domain_dimensionless_signature():
    from nia.domains import IdealGasDomain, OhmDomain

    net = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    net.add(gas)
    net.add(ohm)
    shared = net.find_shared_structure(gas.id, ohm.id)
    assert shared.common_dimensionless_signatures
    assert "ratio_law" in shared.common_law_forms
    assert shared.score > 0.9


def test_build_hierarchy_from_composition_and_derivation():
    net = MechanismNetwork()
    first = _chain_mechanism("first", "x", "y")
    second = _chain_mechanism("second", "y", "z")
    net.add(first)
    net.add(second)
    composite = net.compose("both", "both", ["first", "second"])
    hierarchy = net.build_hierarchy()
    assert composite.abstraction_level == 1
    assert composite.derived_from == ["first", "second"]
    assert hierarchy.levels[0] == ["first", "second"]
    assert hierarchy.levels[1] == ["both"]
    assert hierarchy.parents["both"] == ["first", "second"]
    assert hierarchy.children["first"] == ["both"]
    assert hierarchy.roots == ["first", "second"]
    assert hierarchy.leaves == ["both"]
    assert "both" in hierarchy.to_dict()["levels"]["1"]


def test_build_hierarchy_rejects_unknown_parent_cycle_and_bad_level():
    unknown = Mechanism(id="unknown", name="unknown", domain="d",
                        abstraction_level=1, derived_from=["missing"])
    net = MechanismNetwork()
    net.add(unknown)
    with pytest.raises(ValueError):
        net.build_hierarchy()

    first = _chain_mechanism("first", "x", "y")
    second = _chain_mechanism("second", "y", "z")
    first.abstraction_level = 1
    second.abstraction_level = 1
    first.derived_from = ["second"]
    second.derived_from = ["first"]
    net = MechanismNetwork()
    net.add(first)
    net.add(second)
    with pytest.raises(ValueError):
        net.build_hierarchy()

    parent = _chain_mechanism("parent", "x", "y")
    parent.abstraction_level = 1
    child = _chain_mechanism("child", "y", "z")
    child.abstraction_level = 1
    child.derived_from = ["parent"]
    net = MechanismNetwork()
    net.add(parent)
    net.add(child)
    with pytest.raises(ValueError):
        net.build_hierarchy()


def _linear_mechanism(mid: str, coefficient: float, level: int = 0,
                      derived_from: list[str] | None = None) -> Mechanism:
    law = Law("law", ["x"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([coefficient], [[0.01]])})
    return Mechanism(
        id=mid, name=mid, domain="d",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)],
        abstraction_level=level, derived_from=list(derived_from or []))


def test_detect_inconsistencies_across_levels():
    micro = _linear_mechanism("micro", 2.0)
    macro = _linear_mechanism("macro", 2.0, level=1, derived_from=["micro"])
    net = MechanismNetwork()
    net.add(micro)
    net.add(macro)
    report = net.detect_inconsistencies_across_levels()
    assert report.is_consistent
    assert report.checked_outputs > 0

    wrong = _linear_mechanism("wrong", 3.0, level=1, derived_from=["micro"])
    net.add(wrong)
    report = net.detect_inconsistencies_across_levels()
    assert not report.is_consistent
    assert report.inconsistencies[0].child_id == "wrong"
    assert report.inconsistencies[0].relative_error > 0.1
    assert report.to_dict()["inconsistencies"]


def test_compress_for_understanding_removes_redundancy_without_changing_predictions():
    law = Law("law", ["x"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id="m", name="m", domain="d",
        entities=[Entity("x"), Entity("y"), Entity("ghost")], laws=[law],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 1.0, 10.0),
                             ValidityCondition.positive("x")])
    net = MechanismNetwork()
    net.add(mechanism)
    result = net.compress_for_understanding("m")
    assert result.accepted
    assert result.removed_conditions
    assert result.removed_entities == ["ghost"]
    compressed = net.get("m")
    assert compressed.revision == 2
    assert "[compressed]" in compressed.description
    assert compressed.validate() == []
    assert compressed.predict({"x": 3.0}).values["y"] == pytest.approx(6.0)
    assert len(compressed.entities) == 2
    assert not any(condition.kind == "positive"
                   for condition in compressed.validity_conditions)
    assert "remove_redundant_conditions" in result.to_dict()["steps"][0]["step"] or any(
        step["step"] == "remove_redundant_conditions" for step in result.steps)


def test_qualitative_behaviour_is_measured_and_shared_across_ratio_laws():
    from nia.domains import IdealGasDomain, OhmDomain

    net = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    net.add(gas)
    net.add(ohm)
    shared = net.find_shared_structure(gas.id, ohm.id)
    assert shared.qualitative_measured
    assert shared.common_qualitative_behaviors
    assert any("increasing" in signature
               for signature in shared.common_qualitative_behaviors)
    assert any("decreasing" in signature
               for signature in shared.common_qualitative_behaviors)


def test_shared_principle_registry_requires_both_mechanisms():
    from dataclasses import replace

    from nia.domains import IdealGasDomain, OhmDomain

    net = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    net.add(gas)
    net.add(ohm)
    principle = net.unify(gas.id, ohm.id)
    assert principle is not None
    net.register_principle(principle)
    assert net.has_principle(gas.id, ohm.id)
    assert net.principle_for(ohm.id, gas.id) is principle
    assert net.principles() == [principle]
    with pytest.raises(KeyError):
        net.register_principle(replace(principle, target_id="missing"))


def test_specialize_installs_target_law_with_parameter_uncertainty():
    from nia.domains import IdealGasDomain, OhmDomain

    net = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    net.add(gas)
    net.add(ohm)
    principle = net.unify(gas.id, ohm.id)
    assert principle is not None
    domain = OhmDomain()
    rng = np.random.default_rng(0)
    train = domain.sample(300, rng)
    holdout = domain.sample(300, rng)
    result = net.specialize(principle, train, holdout)
    assert result.installed
    mechanism = result.mechanism
    assert mechanism is not None
    assert mechanism.id == "gt_ohm_specialized"
    assert mechanism.laws[0].form == "ratio_law"
    assert mechanism.derived_from == ["gt_ideal_gas"]
    assert mechanism.abstraction_level == 1
    assert mechanism.validate() == []
    assert float(mechanism.laws[0].params["a"].mean()[0]) == pytest.approx(
        1.0, rel=0.02)
    assert result.transfer.parameter_sd["a"] >= 0.0
    assert mechanism.predict({"V": 2.0, "R": 4.0}).values["I"] == pytest.approx(
        0.5, rel=0.02)
    assert result.to_dict()["installed"]


def test_specialize_rejects_data_that_does_not_transfer():
    from nia.domains import IdealGasDomain, OhmDomain

    net = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    net.add(gas)
    net.add(ohm)
    principle = net.unify(gas.id, ohm.id)
    assert principle is not None
    rng = np.random.default_rng(1)
    train = {"V": rng.uniform(1.0, 10.0, 200),
             "R": rng.uniform(1.0, 10.0, 200),
             "I": rng.normal(size=200)}
    holdout = {"V": rng.uniform(1.0, 10.0, 200),
               "R": rng.uniform(1.0, 10.0, 200),
               "I": rng.normal(size=200)}
    result = net.specialize(principle, train, holdout)
    assert not result.installed
    assert result.mechanism is None
    assert "did not transfer" in result.reason
