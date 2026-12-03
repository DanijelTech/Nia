
import pytest

from nia.core.mechanism import Mechanism, Prediction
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
    assert repaired.revision == 2
    assert repaired.laws[0].form == "ratio_law"
    assert float(repaired.laws[0].params["p0"].mean()[0]) == pytest.approx(
        8.314, rel=0.01)
    assert network.get("consumer").status == "invalidated"
    assert len(network.history(mechanism.id)) == 2
    assert outcome.evidence_id is not None
