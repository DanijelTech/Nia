import json

import numpy as np
import pytest

from nia.core import Mechanism, MechanismNetwork, Prediction
from nia.data.adapters import SimulationAdapter
from nia.domains import IdealGasDomain
from nia.memory import MemoryStore
from nia.__main__ import main
from nia.research import AutonomousResearcher, DenyExternalActions, FileStopSwitch
from nia.research.agenda import ResearchAgenda
from nia.research.autonomy import (
    ResearchJournal, load_network_from_memory, task_id_for_question,
)
from nia.resources import ResourceBudget, ResourceGovernor


def _gas() -> Mechanism:
    return IdealGasDomain().ground_truth_mechanism()


def _gas_with_prediction() -> Mechanism:
    mechanism = _gas()
    mechanism.predictions.append(Prediction(
        "pressure at 300 K and 0.02 m^3",
        {"T": 300.0, "V": 0.02},
        {"P": 8.314 * 300.0 / 0.02},
        {"P": (120000.0, 130000.0)}))
    mechanism.evidence_ids.append("ev_seed")
    return mechanism


class _ExternalAdapter:
    can_intervene = True
    is_external = True

    def __init__(self) -> None:
        self.calls = 0

    def run(self, point: object) -> dict[str, float]:
        mapping = point
        assert isinstance(mapping, dict)
        self.calls += 1
        return {"P": 8.314 * float(mapping["T"]) / float(mapping["V"])}

    def observe(self, n: int,
                rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        rng = rng or np.random.default_rng(0)
        data = IdealGasDomain().sample(n, rng)
        self.calls += 1
        return data


def test_journal_records_and_persists(tmp_path):
    path = tmp_path / "journal.db"
    journal = ResearchJournal(path)
    event = journal.record("approval", "task-1", "m", "approved", "ok",
                           {"question": "q"})
    journal.mark_completed("task-1", "completed", "done", {"value": 1})
    assert event.event_id > 0
    assert journal.is_completed("task-1")
    assert journal.get_completed("task-1")["status"] == "completed"
    assert journal.stats() == {"events": 1, "completed_tasks": 1}
    journal.close()

    reopened = ResearchJournal(path)
    assert reopened.events()[0].task_id == "task-1"
    assert reopened.completed_task_ids() == {"task-1"}
    reopened.close()


def test_task_ids_are_deterministic_and_detail_sensitive():
    question = ResearchAgenda(_network_with(_gas())).next_question()
    assert question is not None
    first = task_id_for_question(question)
    assert first == task_id_for_question(question)
    question.details = {**question.details, "extra": [1, 2]}
    assert task_id_for_question(question) != first


def _network_with(mechanism: Mechanism) -> MechanismNetwork:
    network = MechanismNetwork()
    network.add(mechanism)
    return network


def test_session_executes_internal_tasks_and_audits(tmp_path):
    gas = _gas()
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    session = AutonomousResearcher(
        network, memory, SimulationAdapter(IdealGasDomain()), journal,
        max_steps=3, rng=np.random.default_rng(0))
    result = session.run()
    assert result.completed >= 2
    assert result.blocked == 0
    assert result.stopped_because in {"max_steps", "no_unattempted_question"}
    assert len({step["task_id"] for step in result.steps}) == len(result.steps)
    kinds = [step["kind"] for step in result.steps]
    assert "gather_evidence" in kinds
    assert result.audit_events >= len(result.steps) * 2
    assert journal.stats()["completed_tasks"] >= 2
    assert all(event.kind in {"approval", "task"} for event in journal.events())
    json.dumps(result.to_dict())


def test_completed_task_is_skipped_on_resume(tmp_path):
    path = tmp_path / "journal.db"
    journal = ResearchJournal(path)
    gas = _gas()
    network = _network_with(gas)
    question = ResearchAgenda(network).next_question()
    assert question is not None
    assert question.kind == "gather_evidence"
    journal.mark_completed(task_id_for_question(question), "completed", "already done")
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    session = AutonomousResearcher(
        network, memory, SimulationAdapter(IdealGasDomain()), journal,
        max_steps=1, rng=np.random.default_rng(0))
    result = session.run()
    assert result.steps
    assert result.steps[0]["kind"] != "gather_evidence"
    journal.close()


def test_session_recovers_network_from_memory(tmp_path):
    gas = _gas()
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    restored = load_network_from_memory(memory)
    assert gas.id in restored
    assert restored.get(gas.id).status == "active"


def test_external_action_requires_approval(tmp_path):
    gas = _gas_with_prediction()
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    adapter = _ExternalAdapter()
    journal = ResearchJournal(tmp_path / "journal.db")
    session = AutonomousResearcher(
        network, memory, adapter, journal,
        approval=DenyExternalActions(allow_external=False), max_steps=1)
    result = session.run()
    assert result.blocked == 1
    assert result.steps[0]["status"] == "blocked"
    assert adapter.calls == 0
    assert any(event.kind == "approval" and event.status == "denied"
               for event in journal.events())


def test_external_action_can_be_explicitly_allowed(tmp_path):
    gas = _gas_with_prediction()
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    adapter = _ExternalAdapter()
    journal = ResearchJournal(tmp_path / "journal.db")
    session = AutonomousResearcher(
        network, memory, adapter, journal,
        approval=DenyExternalActions(allow_external=True), max_steps=1)
    result = session.run()
    assert result.completed == 1
    assert adapter.calls == 1
    assert result.steps[0]["status"] in {"supported", "refuted"}


def test_kill_switch_stops_before_any_task(tmp_path):
    gas = _gas()
    session = AutonomousResearcher(
        _network_with(gas), MemoryStore(), SimulationAdapter(IdealGasDomain()),
        ResearchJournal(tmp_path / "journal.db"), max_steps=5,
        stop_requested=lambda: True)
    result = session.run()
    assert result.stopped_because == "kill_switch"
    assert result.steps == []
    assert result.audit_events == 0


def test_file_stop_switch(tmp_path):
    path = tmp_path / "STOP"
    switch = FileStopSwitch(path)
    assert not switch()
    path.write_text("stop", encoding="utf-8")
    assert switch()


def test_resource_budget_blocks_session(tmp_path):
    gas = _gas()
    memory = MemoryStore(tmp_path / "memory.db")
    memory.put_mechanism(gas, tier=1)
    governor = ResourceGovernor(ResourceBudget(
        ram_bytes=1000, disk_bytes=1, vram_bytes=1000))
    journal = ResearchJournal(tmp_path / "journal.db")
    session = AutonomousResearcher(
        _network_with(gas), memory, SimulationAdapter(IdealGasDomain()),
        journal, governor=governor, max_steps=1)
    result = session.run()
    assert result.stopped_because == "resource_budget"
    assert any(event.kind == "resource" for event in journal.events())


def test_cli_runs_autonomous_session(capsys):
    assert main(["--domain", "ideal_gas", "--autonomous-steps", "1", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    session = payload["autonomous_session"]
    assert session["completed"] >= 1
    assert session["steps"]


def test_journal_rejects_negative_limit(tmp_path):
    journal = ResearchJournal(tmp_path / "journal.db")
    with pytest.raises(ValueError):
        journal.events(limit=-1)
