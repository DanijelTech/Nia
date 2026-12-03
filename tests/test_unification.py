import json

import numpy as np
import pytest

from nia.core import Entity, Law, Mechanism, MechanismNetwork
from nia.domains import IdealGasDomain, OhmDomain
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _ratio_mechanism(mid: str, unused_input: bool = False) -> Mechanism:
    law = Law(
        "ratio", ["x", "z", "w"] if unused_input else ["x", "z"], ["y"],
        {"y": Binary("mul", Param("a"), Binary("div", Var("x"), Var("z")))},
        {"a": Gaussian([1.0], [[0.01]])}, form="ratio_law")
    return Mechanism(
        id=mid, name=mid, domain="d",
        entities=[Entity("x"), Entity("z"), Entity("w"), Entity("y")],
        laws=[law], causal_edges=[("x", "y"), ("z", "y")])


def _product_mechanism(mid: str) -> Mechanism:
    law = Law(
        "product", ["x", "z"], ["y"],
        {"y": Binary("mul", Param("a"), Binary("mul", Var("x"), Var("z")))},
        {"a": Gaussian([1.0], [[0.01]])}, form="product_law")
    return Mechanism(
        id=mid, name=mid, domain="d",
        entities=[Entity("x"), Entity("z"), Entity("y")],
        laws=[law], causal_edges=[("x", "y"), ("z", "y")])


def _network() -> MechanismNetwork:
    network = MechanismNetwork()
    network.add(IdealGasDomain().ground_truth_mechanism())
    network.add(OhmDomain().ground_truth_mechanism())
    return network


def test_unify_ideal_gas_and_ohm_into_role_principle():
    network = _network()
    principle = network.unify("gt_ideal_gas", "gt_ohm")
    assert principle is not None
    assert principle.form == "ratio_law"
    assert principle.score == pytest.approx(1.0)
    bindings = {(binding.role, binding.source, binding.target)
                for binding in principle.role_bindings}
    assert ("output", "P", "I") in bindings
    assert ("input_0", "T", "V") in bindings
    assert ("input_1", "V", "R") in bindings
    assert ("parameter_0", "k", "a") in bindings
    assert principle.canonical_expression.variables() == {"input_0", "input_1"}
    assert principle.canonical_expression.parameters() == {"parameter_0"}
    json.dumps(principle.to_dict())


def test_principle_transfers_ideal_gas_structure_to_ohm():
    network = _network()
    principle = network.unify("gt_ideal_gas", "gt_ohm")
    assert principle is not None
    domain = OhmDomain()
    rng = np.random.default_rng(0)
    train = domain.sample(400, rng)
    holdout = domain.sample(400, rng)
    result = principle.transfer(train, holdout, tolerance=0.05)
    assert result.transferred
    assert result.transfer_error < 0.05
    assert result.transfer_error < result.baseline_error
    assert result.fitted_parameters["a"] == pytest.approx(1.0, rel=0.02)
    assert result.n_train == 400
    assert result.n_holdout == 400
    json.dumps(result.to_dict())


def test_principle_transfers_ohm_structure_to_ideal_gas():
    network = _network()
    principle = network.unify("gt_ohm", "gt_ideal_gas")
    assert principle is not None
    domain = IdealGasDomain()
    rng = np.random.default_rng(1)
    train = domain.sample(400, rng)
    holdout = domain.sample(400, rng)
    result = principle.transfer(train, holdout, tolerance=0.05)
    assert result.transferred
    assert result.transfer_error < 0.05
    assert result.fitted_parameters["k"] == pytest.approx(8.314, rel=0.02)


def test_surface_similarity_is_not_unified():
    network = MechanismNetwork()
    network.add(_ratio_mechanism("ratio"))
    network.add(_product_mechanism("product"))
    assert network.unify("ratio", "product") is None


def test_unalignable_declared_inputs_are_not_unified():
    network = MechanismNetwork()
    network.add(_ratio_mechanism("ratio_with_extra", unused_input=True))
    network.add(_ratio_mechanism("ratio"))
    assert network.unify("ratio_with_extra", "ratio") is None


def test_transfer_rejects_missing_target_roles():
    network = _network()
    principle = network.unify("gt_ideal_gas", "gt_ohm")
    assert principle is not None
    with pytest.raises(KeyError):
        principle.transfer({"I": np.array([1.0]), "V": np.array([1.0])},
                           {"I": np.array([1.0]), "V": np.array([1.0])})
