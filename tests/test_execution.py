
import numpy as np
import pytest

from nia.core.evidence import Evidence
from nia.core.mechanism import (
    Entity, Law, Mechanism, Prediction, ValidityCondition,
)
from nia.expression import Binary, Param, Unary, Var
from nia.uncertainty import Gaussian
from nia.core.network import MechanismNetwork
from nia.data.adapters import SimulationAdapter
from nia.domains import IdealGasDomain, OhmDomain
from nia.memory import MemoryStore
from nia.research.agenda import ResearchQuestion
from nia.research.execution import ResearchExecutor


def _gas_mechanism() -> object:
    mechanism = IdealGasDomain().ground_truth_mechanism()
    mechanism.predictions.append(Prediction(
        "pressure at 300 K and 0.02 m^3",
        {"T": 300.0, "V": 0.02},
        {"P": 8.314 * 300.0 / 0.02},
        {"P": (120000.0, 130000.0)}))
    return mechanism


class _StepAdapter:
    can_intervene = True
    is_external = False

    def run(self, point):
        x = point["x"]
        return {"y": 2.0 * x if x <= 10.0 else 100.0}

    def observe(self, limit, rng):
        x = np.linspace(0.0, 10.0, 50)
        return {"x": x, "y": 2.0 * x}


def _broken_mechanism() -> Mechanism:
    law = Law(
        "toy_law", ["x"], ["y"],
        {"y": Binary("mul", Param("a"), Var("x"))},
        {"a": Gaussian([2.0], [[1e-12]])})
    return Mechanism(
        id="broken", name="broken", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[law], causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 12.0)])


def test_falsify_aggressively_refutes_and_records_counter_evidence():
    mechanism = _broken_mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory, _StepAdapter())
    outcome = executor.execute(ResearchQuestion(
        "falsify_aggressively", mechanism.id, 0.78, ""))
    assert outcome.status == "refuted"
    assert mechanism.counter_evidence
    assert any("aggressive falsification" in limitation
               for limitation in mechanism.limitations)
    assert outcome.evidence_id is not None


def test_test_prediction_supports_and_records_evidence():
    mechanism = _gas_mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, SimulationAdapter(IdealGasDomain()))
    question = ResearchQuestion("test_prediction", mechanism.id, 0.75, "")
    outcome = executor.execute(question)
    assert outcome.status == "supported"
    assert outcome.evidence_id is not None
    assert mechanism.predictions[0].status == "supported"
    assert outcome.evidence_id in mechanism.evidence_ids
    assert memory.get(outcome.evidence_id).kind == "evidence"


def test_test_prediction_can_refute_and_record_counter_evidence():
    mechanism = _gas_mechanism()
    mechanism.predictions[0].interval = {"P": (1.0, 2.0)}
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, SimulationAdapter(IdealGasDomain()))
    outcome = executor.execute(
        ResearchQuestion("test_prediction", mechanism.id, 0.75, ""))
    assert outcome.status == "refuted"
    assert mechanism.predictions[0].status == "refuted"
    assert outcome.evidence_id in mechanism.counter_evidence


def test_gather_evidence_and_derive_predictions():
    mechanism = IdealGasDomain().ground_truth_mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, SimulationAdapter(IdealGasDomain()))
    gathered = executor.execute(
        ResearchQuestion("gather_evidence", mechanism.id, 0.8, ""))
    assert gathered.status == "completed"
    assert gathered.details["rows"] == 50
    stored = memory.get_evidence(gathered.evidence_id)
    assert stored.n_observations <= 32
    assert stored.context["n_rows"] == 50

    derived = executor.execute(
        ResearchQuestion("derive_predictions", mechanism.id, 0.6, ""))
    assert derived.status == "completed"
    assert mechanism.predictions
    prediction = mechanism.predictions[0]
    assert prediction.status == "untested"
    assert prediction.interval


def test_blocked_and_shared_structure_outcomes():
    network = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    network.add(gas)
    network.add(ohm)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory)
    blocked = executor.execute(ResearchQuestion("repair", gas.id, 1.0, ""))
    assert blocked.status == "blocked"
    shared = executor.execute(ResearchQuestion(
        "investigate_shared_structure", f"{gas.id}|{ohm.id}", 0.2, ""))
    assert shared.status == "completed"
    assert shared.details["score"] > 0.5


def test_executor_persists_mechanism_mutations():
    mechanism = IdealGasDomain().ground_truth_mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory, SimulationAdapter(IdealGasDomain()))

    gathered = executor.execute(
        ResearchQuestion("gather_evidence", mechanism.id, 0.8, ""))
    assert gathered.status == "completed"
    stored = memory.get_mechanism(mechanism.id)
    assert gathered.evidence_id in stored.evidence_ids

    derived = executor.execute(
        ResearchQuestion("derive_predictions", mechanism.id, 0.6, ""))
    assert derived.status == "completed"
    assert memory.get_mechanism(mechanism.id).predictions


def test_executor_evidence_ids_do_not_overwrite_prior_evidence():
    mechanism = IdealGasDomain().ground_truth_mechanism()
    mechanism.id = "m"
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_evidence(Evidence(
        "exec_0001_m", "prior", "must survive",
        {"x": np.array([1.0])}))
    executor = ResearchExecutor(network, memory, SimulationAdapter(IdealGasDomain()))
    outcome = executor.execute(ResearchQuestion("gather_evidence", "m", 0.8, ""))
    assert outcome.status == "completed"
    assert outcome.evidence_id != "exec_0001_m"
    assert memory.get_evidence("exec_0001_m").description == "must survive"


class _ChainAdapter:
    can_intervene = True
    is_external = False

    def run(self, point: object) -> dict[str, float]:
        mapping = point
        assert isinstance(mapping, dict)
        x = float(mapping["x"])
        return {"x": x, "y": 2.0 * x, "z": 6.0 * x}

    def observe(self, n: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        rng = rng or np.random.default_rng(0)
        x = rng.uniform(1.0, 2.0, size=n)
        return {"x": x, "y": 2.0 * x, "z": 6.0 * x}


def test_repair_refits_dependent_laws_in_dependency_order():
    from nia.core.mechanism import Entity, Law
    from nia.expression import Binary, Param, Var
    from nia.uncertainty import Gaussian

    y_law = Law("first", ["x"], ["y"],
                {"y": Binary("mul", Param("a"), Var("x"))},
                {"a": Gaussian([2.0], [[0.01]])})
    z_law = Law("second", ["y"], ["z"],
                {"z": Binary("mul", Param("b"), Var("y"))},
                {"b": Gaussian([3.0], [[0.01]])})
    mechanism = Mechanism(
        id="chain", name="chain", domain="test",
        entities=[Entity("x"), Entity("y"), Entity("z")],
        laws=[y_law, z_law], causal_edges=[("x", "y"), ("y", "z")])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, _ChainAdapter())
    outcome = executor.execute(ResearchQuestion("repair", "chain", 1.0, ""))
    assert outcome.status == "completed"
    repaired = network.get("chain")
    assert repaired.status == "active"
    assert repaired.revision == 2
    assert [law.outputs[0] for law in repaired.laws] == ["y", "z"]
    assert repaired.laws[1].inputs == ["y"]
    assert ("y", "z") in repaired.causal_edges
    assert memory.get_mechanism("chain").revision == 2


def test_repair_blocks_when_adapter_cannot_generate_new_evidence():
    from nia.data.adapters import HistoricalDatasetAdapter
    from nia.data import load_trees_dataset

    mechanism = IdealGasDomain().ground_truth_mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(
        network, memory, HistoricalDatasetAdapter(load_trees_dataset()))
    outcome = executor.execute(ResearchQuestion("repair", mechanism.id, 1.0, ""))
    assert outcome.status == "blocked"
    assert "new experiments" in outcome.summary
    assert network.get(mechanism.id).revision == 1


def test_reduce_uncertainty_refits_from_fresh_evidence():
    mechanism = _gas_mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, SimulationAdapter(IdealGasDomain()))
    outcome = executor.execute(
        ResearchQuestion("reduce_uncertainty", mechanism.id, 0.5, ""))
    assert outcome.status == "completed"
    assert network.get(mechanism.id).revision == 2
    assert network.get(mechanism.id).status == "active"


def test_repair_refits_and_replaces_revision():
    from nia.core.mechanism import Entity, Law
    from nia.expression import Var

    mechanism = _gas_mechanism()
    mechanism.predictions[0].status = "refuted"
    dependent = Mechanism(
        id="consumer", name="consumer", domain="d",
        entities=[Entity("P"), Entity("Q")],
        laws=[Law("use", ["P"], ["Q"], {"Q": Var("P")})],
        causal_edges=[("P", "Q")])
    network = MechanismNetwork()
    network.add(mechanism)
    network.add(dependent)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, SimulationAdapter(IdealGasDomain()))
    outcome = executor.execute(
        ResearchQuestion("repair", mechanism.id, 1.0, ""))
    assert outcome.status == "completed"
    repaired = network.get(mechanism.id)
    assert repaired.status == "active"
    assert repaired.revision == 2
    assert repaired.laws[0].form == "ratio_law"
    assert float(repaired.laws[0].params["p0"].mean()[0]) == pytest.approx(
        8.314, rel=0.01)
    assert network.get("consumer").status == "invalidated"
    assert len(network.history(mechanism.id)) == 2
    assert outcome.evidence_id is not None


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


def test_deepen_mechanism_installs_verified_deeper_parents():
    network = MechanismNetwork()
    micro = _linear_mechanism("micro", 2.0)
    macro = _linear_mechanism("macro", 2.0, level=1)
    network.add(micro)
    network.add(macro)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "deepen_mechanism", "macro", 0.88, ""))
    assert outcome.status == "completed"
    assert network.get("macro").derived_from == ["micro"]
    assert outcome.evidence_id is not None
    evidence = memory.get_evidence(outcome.evidence_id)
    assert evidence.context["source"] == "deeper_explanation"
    assert evidence.context["explanations"][0]["agreed"]


def test_deepen_mechanism_refutes_an_inert_causal_edge():
    law = Law("law", ["x", "z"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id="inert", name="inert", domain="d",
        entities=[Entity("x"), Entity("z"), Entity("y")], laws=[law],
        causal_edges=[("x", "y"), ("z", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0),
                             ValidityCondition.in_range("z", 0.0, 10.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "deepen_mechanism", "inert", 0.65, ""))
    assert outcome.status == "refuted"
    assert mechanism.counter_evidence
    assert any("structural defect" in limitation
               for limitation in mechanism.limitations)


def test_falsify_aggressively_runs_structural_audit_without_an_adapter():
    law = Law("law", ["x", "z"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id="structural", name="structural", domain="d",
        entities=[Entity("x"), Entity("z"), Entity("y")], laws=[law],
        causal_edges=[("x", "y"), ("z", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0),
                             ValidityCondition.in_range("z", 0.0, 10.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory, adapter=None)
    outcome = executor.execute(ResearchQuestion(
        "falsify_aggressively", "structural", 0.72, ""))
    assert outcome.status == "refuted"
    assert mechanism.counter_evidence
    assert outcome.details["source"] == "structural_falsification"


def test_cross_domain_unification_registers_principle_and_transfers():
    network = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    network.add(gas)
    network.add(ohm)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory,
                                SimulationAdapter(OhmDomain()))
    outcome = executor.execute(ResearchQuestion(
        "cross_domain_unification", f"{gas.id}|{ohm.id}", 0.95, ""))
    assert outcome.status == "completed"
    assert network.has_principle(gas.id, ohm.id)
    assert outcome.details["transfer"]["transferred"]
    assert outcome.details["source"] == "transfer"
    assert outcome.details["specialization"]["installed"]
    specialized = network.get("gt_ohm_specialized")
    assert specialized.laws
    assert specialized.derived_from == ["gt_ideal_gas"]
    assert specialized.predict({"V": 2.0, "R": 4.0}).values["I"] == pytest.approx(
        0.5, rel=0.02)
    assert any("principle" in limitation for limitation in gas.limitations)


def test_seek_deeper_principle_registers_the_best_aligned_partner():
    network = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    network.add(gas)
    network.add(ohm)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "seek_deeper_principle", gas.id, 0.7, ""))
    assert outcome.status == "completed"
    assert network.has_principle(gas.id, ohm.id)
    assert outcome.evidence_id is not None


def test_metacognitive_gap_derives_validity_ranges_from_observations():
    law = Law("gas", ["T", "V"], ["P"],
              {"P": Binary("mul", Param("k"), Binary("div", Var("T"), Var("V")))},
              {"k": Gaussian([8.314], [[1e-6]])})
    mechanism = Mechanism(
        id="unbounded", name="unbounded", domain="thermodynamics",
        entities=[Entity("T"), Entity("V"), Entity("P")], laws=[law],
        causal_edges=[("T", "P"), ("V", "P")])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory,
                                SimulationAdapter(IdealGasDomain()))
    gap = {"kind": "no_validity", "target": mechanism.id,
           "reason": "mechanism has no validity conditions"}
    outcome = executor.execute(ResearchQuestion(
        "metacognitive_gap", mechanism.id, 0.8, "", {"gap": gap}))
    assert outcome.status == "completed"
    assert {condition.variable for condition in mechanism.validity_conditions} == {
        "T", "V"}
    assert outcome.details["ranges"]
    evidence = memory.get_evidence(outcome.evidence_id)
    assert evidence.context["source"] == "validity_derivation"


def test_gather_evidence_measures_novelty_coverage():
    mechanism = IdealGasDomain().ground_truth_mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory,
                                SimulationAdapter(IdealGasDomain()))
    outcome = executor.execute(ResearchQuestion(
        "gather_evidence", mechanism.id, 0.8, ""))
    assert outcome.status == "completed"
    coverage = outcome.details["novelty_coverage"]
    assert coverage["measured"]
    assert coverage["unknown_fraction"] > 0.5
    assert any("validity region" in limitation
               for limitation in mechanism.limitations)


def test_quantify_mechanism_turns_qualitative_structure_into_a_law():
    from nia.core.mechanism import QualitativeRelation

    mechanism = Mechanism(
        id="qualitative", name="qualitative", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[],
        causal_edges=[("x", "y")],
        qualitative_relations=[QualitativeRelation("x", "y", "+", 0.9)],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory, _StepAdapter())
    outcome = executor.execute(ResearchQuestion(
        "quantify_mechanism", "qualitative", 0.9, ""))
    assert outcome.status == "completed"
    quantified = network.get("qualitative")
    assert quantified.laws
    assert quantified.predict({"x": 3.0}).values["y"] == pytest.approx(6.0)
    assert quantified.revision == 2
    assert quantified.qualitative_relations
    assert outcome.details["expression"]


def test_deepen_mechanism_blocks_a_lawless_qualitative_mechanism():
    from nia.core.mechanism import QualitativeRelation

    mechanism = Mechanism(
        id="qualitative", name="qualitative", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[],
        causal_edges=[("x", "y")],
        qualitative_relations=[QualitativeRelation("x", "y", "+", 0.9)],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "deepen_mechanism", "qualitative", 0.5, ""))
    assert outcome.status == "blocked"
    assert "quantify it first" in outcome.summary


def test_executor_compresses_for_understanding():
    mechanism = Mechanism(
        id="compressible", name="compressible", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("compressible", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([1.0], [[1e-4]])},
                  form="linear_law")],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 1.0, 2.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory, _StepAdapter())
    outcome = executor.execute(ResearchQuestion(
        "compress_for_understanding", "compressible", 0.55, ""))
    assert outcome.status == "completed"
    compressed = network.get("compressible")
    assert compressed.revision == 2
    assert "[compressed]" in compressed.description
    assert outcome.evidence_id is not None


def _level_pair(child_coefficient: float) -> tuple[Mechanism, Mechanism]:
    parent = Mechanism(
        id="parent", name="parent", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("parent", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([2.0], [[1e-9]])})],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 5.0)])
    child = Mechanism(
        id="child", name="child", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("child", ["x"], ["y"],
                  {"y": Binary("mul", Param("b"), Var("x"))},
                  {"b": Gaussian([child_coefficient], [[1e-9]])})],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 5.0)],
        abstraction_level=1, derived_from=["parent"])
    return parent, child


def test_executor_cross_level_consistency_completes_and_refutes():
    parent, child = _level_pair(2.0)
    network = MechanismNetwork()
    network.add(parent)
    network.add(child)
    memory = MemoryStore()
    memory.put_mechanism(parent, tier=3)
    memory.put_mechanism(child, tier=3)
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "cross_level_consistency", "child", 0.7, ""))
    assert outcome.status == "completed"

    bad_parent, bad_child = _level_pair(3.0)
    bad_network = MechanismNetwork()
    bad_network.add(bad_parent)
    bad_network.add(bad_child)
    bad_memory = MemoryStore()
    bad_memory.put_mechanism(bad_parent, tier=3)
    bad_memory.put_mechanism(bad_child, tier=3)
    bad_executor = ResearchExecutor(bad_network, bad_memory)
    bad_outcome = bad_executor.execute(ResearchQuestion(
        "cross_level_consistency", "child", 0.7, ""))
    assert bad_outcome.status == "refuted"


def test_executor_evolves_a_mechanism():
    mechanism = Mechanism(
        id="evolve_me", name="evolve_me", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("evolve_me", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([0.5], [[1e-4]])},
                  form="linear_law")],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory, _StepAdapter())
    outcome = executor.execute(ResearchQuestion(
        "evolve_mechanisms", "evolve_me", 0.5, ""))
    assert outcome.status == "completed"
    evolved = network.get("evolve_me")
    assert evolved.revision == 2
    assert evolved.predict({"x": 2.0}).values["y"] == pytest.approx(
        4.0, rel=0.05)
    evidence = memory.get_evidence(outcome.evidence_id)
    assert evidence.context["source"] == "evolution"


class _BoundaryAdapter:
    can_intervene = False
    is_external = False

    def run(self, point):
        return {"y": 2.0 * point["x"]}

    def observe(self, limit, rng):
        x = np.linspace(0.0, 12.0, 121)
        return {"x": x, "y": np.where(x <= 10.0, 2.0 * x, 100.0)}


def test_executor_probes_and_narrows_validity_boundary():
    mechanism = Mechanism(
        id="boundary", name="boundary", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("boundary", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([2.0], [[1e-9]])})],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 12.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory, _BoundaryAdapter())
    outcome = executor.execute(ResearchQuestion(
        "probe_validity_boundary", "boundary", 0.6, "",
        {"variable": "x", "output": "y", "bounds": {"x": [0.0, 12.0]}}))
    assert outcome.status == "completed"
    ranges = [condition for condition in mechanism.validity_conditions
              if condition.variable == "x" and condition.kind == "range"]
    assert len(ranges) == 1
    assert 9.5 <= float(ranges[0].high) < 12.0
    assert any("validity boundary probed" in limitation
               for limitation in mechanism.limitations)
    assert outcome.evidence_id is not None


def test_executor_resolves_level_conflict_as_counter_evidence():
    parent, child = _level_pair(3.0)
    network = MechanismNetwork()
    network.add(parent)
    network.add(child)
    memory = MemoryStore()
    memory.put_mechanism(parent, tier=3)
    memory.put_mechanism(child, tier=3)
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "resolve_level_conflict", "child", 0.95, "",
        {"parent": "parent", "output": "y"}))
    assert outcome.status == "refuted"
    assert child.counter_evidence
    assert any("cross-level conflict" in item
               for item in child.counter_evidence)
    evidence = memory.get_evidence(outcome.evidence_id)
    assert evidence.context["source"] == "cross_level_conflict"


def test_structural_falsification_invalidates_a_nonfinite_mechanism():
    law = Law("sqrt_law", ["x"], ["y"],
              {"y": Unary("sqrt", Var("x"))}, {})
    mechanism = Mechanism(
        id="nan_boundary", name="nan_boundary", domain="toy",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", -1.0, 1.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "falsify_aggressively", "nan_boundary", 0.8, ""))
    assert outcome.status == "refuted"
    assert mechanism.status == "invalidated"
    assert mechanism.counter_evidence
    assert any("boundary prediction is not finite" in limitation
               for limitation in mechanism.limitations)


def test_executor_records_a_reasoning_audit():
    mechanism = _gas_mechanism()
    network = MechanismNetwork()
    network.add(mechanism)
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    executor = ResearchExecutor(network, memory)
    outcome = executor.execute(ResearchQuestion(
        "audit_reasoning", mechanism.id, 0.45, ""))
    assert outcome.status == "completed"
    evidence = memory.get_evidence(outcome.evidence_id)
    assert evidence.context["source"] == "reasoning_trace"
    assert evidence.context["steps"]
    assert evidence.context["failure_conditions"]
    assert any("reasoning trace recorded" in limitation
               for limitation in mechanism.limitations)
