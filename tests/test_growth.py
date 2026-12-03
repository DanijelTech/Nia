import json

import numpy as np

from nia.core.evidence import Evidence
from nia.core.mechanism import Entity, Law, Mechanism, Prediction, ValidityCondition
from nia.core.network import MechanismNetwork
from nia.expression import Binary, Param, Var
from nia.memory import MemoryStore
from nia.metacognition import understanding_snapshot
from nia.research.autonomy import ResearchJournal
from nia.status import main as status_main
from nia.uncertainty import Gaussian


def _mechanism() -> Mechanism:
    law = Law(
        "toy_law", ["x"], ["y"],
        {"y": Binary("mul", Param("a"), Var("x"))},
        {"a": Gaussian([2.0], [[0.01]])})
    mechanism = Mechanism(
        id="toy_mechanism", name="toy", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[law], causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])
    mechanism.predictions.append(Prediction(
        "prediction at x=1", {"x": 1.0}, {"y": 2.0}, {"y": (1.0, 3.0)}))
    return mechanism


def test_understanding_snapshot_counts_mechanisms_evidence_and_predictions():
    mechanism = _mechanism()
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    memory.put_evidence(Evidence(
        id="ev_1", source="test", description="evidence",
        data={"x": np.array([1.0])}, context={}))
    network = MechanismNetwork()
    network.add(mechanism)

    snapshot = understanding_snapshot(network, memory)
    assert snapshot.mechanisms == 1
    assert snapshot.active_mechanisms == 1
    assert snapshot.invalidated_mechanisms == 0
    assert snapshot.evidence_items == 1
    assert snapshot.predictions == 1
    assert snapshot.untested_predictions == 1
    assert snapshot.inconclusive_predictions == 0
    assert snapshot.mean_parameter_relative_uncertainty is not None
    assert snapshot.domains == {"toy": 1}
    assert snapshot.to_dict()["mechanisms"] == 1
    detail = snapshot.mechanism_details[0]
    assert detail["id"] == "toy_mechanism"
    assert detail["laws"][0]["expressions"]["y"] == "(a mul x)"
    assert detail["laws"][0]["parameters"]["a"]["mean"] == 2.0
    assert detail["predictions"][0]["status"] == "untested"


def test_understanding_snapshot_can_rebuild_from_memory():
    mechanism = _mechanism()
    memory = MemoryStore()
    memory.put_mechanism(mechanism, tier=3)
    snapshot = understanding_snapshot(None, memory)
    assert snapshot.mechanisms == 1
    assert snapshot.active_mechanisms == 1


def test_status_cli_reports_a_snapshot(tmp_path, capsys):
    memory_path = tmp_path / "memory.sqlite"
    journal_path = tmp_path / "journal.sqlite"
    memory = MemoryStore(memory_path)
    memory.put_mechanism(_mechanism(), tier=3)
    journal = ResearchJournal(journal_path)
    journal.record("approval", "task_1", "toy_mechanism", "approved", "ok", {})
    journal.close()

    assert status_main([
        "--memory", str(memory_path),
        "--journal", str(journal_path),
        "--events", "5",
        "--json",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mechanisms"] == 1
    assert payload["journal"]["events"] == 1
    assert payload["mechanism_details"][0]["id"] == "toy_mechanism"
    assert payload["recent_events"][0]["kind"] == "approval"
