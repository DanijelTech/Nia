import pytest
import json

import numpy as np

from nia.core import Mechanism, MechanismNetwork, Prediction
from nia.data.adapters import SimulationAdapter
from nia.domains import IdealGasDomain
from nia.memory import MemoryStore
from nia.__main__ import main
from nia.research import DenyExternalActions, ResearchScheduler
from nia.resources import BranchLimit, ResourceGovernor
from nia.research.agenda import ResearchAgenda, ResearchQuestion
from nia.research.autonomy import (
    ResearchJournal, load_network_from_memory, task_id_for_question,
)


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


def _network_with(mechanism: Mechanism) -> MechanismNetwork:
    network = MechanismNetwork()
    network.add(mechanism)
    return network


def test_scheduler_enqueues_and_executes_internal_tasks(tmp_path):
    gas = _gas()
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    scheduler = ResearchScheduler(
        _network_with(gas), memory, SimulationAdapter(IdealGasDomain()), journal,
        max_steps=2, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.completed >= 1
    assert result.steps
    assert all(step["status"] != "cancelled" for step in result.steps)
    assert journal.queue_stats().get("completed", 0) >= 1
    assert journal.stats()["events"] >= 2
    json.dumps(result.to_dict())


def test_scheduler_persists_queue_and_completed_tasks(tmp_path):
    path = tmp_path / "journal.db"
    gas = _gas()
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(path)
    scheduler = ResearchScheduler(
        _network_with(gas), memory, SimulationAdapter(IdealGasDomain()), journal,
        max_steps=1, rng=np.random.default_rng(0))
    first = scheduler.run()
    assert first.steps
    first_ids = {step["task_id"] for step in first.steps}
    journal.close()

    reopened = ResearchJournal(path)
    restored = load_network_from_memory(memory)
    second_scheduler = ResearchScheduler(
        restored, memory, SimulationAdapter(IdealGasDomain()), reopened,
        max_steps=1, rng=np.random.default_rng(0))
    second = second_scheduler.run()
    assert second.steps
    assert second.steps[0]["task_id"] not in first_ids
    assert first_ids <= reopened.completed_task_ids()
    reopened.close()


def test_interrupted_internal_task_is_requeued(tmp_path):
    gas = _gas()
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    question = ResearchAgenda(network).next_question()
    assert question is not None
    task_id = task_id_for_question(question)
    journal.enqueue(question)
    journal.mark_started(task_id, "simulated crash")
    scheduler = ResearchScheduler(
        network, memory, SimulationAdapter(IdealGasDomain()), journal,
        max_steps=1, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.recovered == 1
    assert result.steps
    assert result.steps[0]["task_id"] == task_id
    assert result.steps[0]["status"] in {"completed", "supported", "refuted"}


def test_interrupted_external_task_requires_human_review(tmp_path):
    gas = _gas_with_prediction()
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    question = ResearchAgenda(network).next_question()
    assert question is not None
    assert question.kind == "test_prediction"
    task_id = task_id_for_question(question)
    journal.enqueue(question)
    journal.mark_started(task_id, "simulated crash during external action")
    adapter = _ExternalAdapter()
    scheduler = ResearchScheduler(
        network, memory, adapter, journal,
        approval=DenyExternalActions(allow_external=False), max_steps=1)
    result = scheduler.run()
    assert result.recovered == 1
    assert result.needs_review == 0  # review is pending, not a failed step
    pending = scheduler.pending_reviews()
    assert [item["task_id"] for item in pending] == [task_id]
    assert adapter.calls == 0

    scheduler.resolve_review(task_id, approve=True, detail="approved by operator")
    allowed = ResearchScheduler(
        network, memory, adapter, journal,
        approval=DenyExternalActions(allow_external=True), max_steps=1)
    second = allowed.run()
    assert second.completed == 1
    assert adapter.calls == 1


def test_stale_queued_task_is_cancelled(tmp_path):
    gas = _gas()
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    question = ResearchQuestion(
        "gather_evidence", gas.id, 1.0, "stale test question")
    journal.enqueue(question)
    gas.evidence_ids.append("ev_now_present")
    scheduler = ResearchScheduler(
        network, memory, SimulationAdapter(IdealGasDomain()), journal,
        max_steps=1, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.cancelled == 1
    assert result.steps[0]["status"] == "cancelled"


def test_scheduler_kill_switch(tmp_path):
    gas = _gas()
    scheduler = ResearchScheduler(
        _network_with(gas), MemoryStore(), SimulationAdapter(IdealGasDomain()),
        ResearchJournal(tmp_path / "journal.db"), max_steps=5,
        stop_requested=lambda: True)
    result = scheduler.run()
    assert result.stopped_because == "kill_switch"
    assert result.steps == []


def test_cli_runs_scheduler(capsys):
    assert main(["--domain", "ideal_gas", "--scheduler-steps", "1", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    session = payload["scheduler_session"]
    assert session["completed"] >= 1
    assert session["steps"]


def test_queue_priority_and_deduplication(tmp_path):
    gas = _gas()
    network = _network_with(gas)
    journal = ResearchJournal(tmp_path / "journal.db")
    questions = ResearchAgenda(network).questions()
    assert len(questions) >= 2
    for question in questions:
        assert journal.enqueue(question)
    assert journal.next_queued() is not None
    assert journal.next_queued()["priority"] == max(q.score for q in questions)
    assert not journal.enqueue(questions[0])


def test_scheduler_blocks_a_branch_when_its_budget_is_exhausted(tmp_path):
    gas = _gas_with_prediction()
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    governor = ResourceGovernor(branch_limit=BranchLimit(max_steps=1))
    scheduler = ResearchScheduler(
        _network_with(gas), memory, SimulationAdapter(IdealGasDomain()),
        journal, governor=governor,
        approval=DenyExternalActions(allow_external=True),
        max_steps=2, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.blocked >= 1
    assert any("exhausted its budget" in step["summary"]
               for step in result.steps)
    assert governor.branch_usage(gas.id)["steps"] == 1


def test_stale_queue_is_drained_in_one_summary_step(tmp_path):
    gas = _gas()
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    for index in range(3):
        journal.enqueue(ResearchQuestion(
            "gather_evidence", gas.id, 1.0, f"stale {index}",
            {"index": index}))
    gas.evidence_ids.append("ev_now_present")
    scheduler = ResearchScheduler(
        network, memory, SimulationAdapter(IdealGasDomain()), journal,
        max_steps=0, rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.cancelled == 3
    assert len(result.steps) == 1
    assert result.steps[0]["task_id"] == "queue_hygiene"
    assert "3 stale" in result.steps[0]["summary"]


def test_agenda_enqueue_is_capped(tmp_path):
    gas = _gas()
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    scheduler = ResearchScheduler(
        network, memory, SimulationAdapter(IdealGasDomain()), journal,
        max_steps=1, max_agenda_questions=1,
        rng=np.random.default_rng(0))
    scheduler._enqueue_agenda()
    assert journal.queue_stats().get("queued", 0) <= 1
    with pytest.raises(ValueError):
        ResearchScheduler(
            network, memory, None, journal, max_agenda_questions=0)


class _ReadOnlyGasAdapter:
    can_intervene = False
    is_external = False

    def run(self, point: object) -> dict[str, float]:
        raise RuntimeError("read-only adapter cannot intervene")

    def observe(self, n: int,
                rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        return IdealGasDomain().sample(n, rng or np.random.default_rng(0))


def test_blocked_top_question_does_not_starve_the_agenda(tmp_path):
    gas = _gas_with_prediction()
    gas.counter_evidence.append("seed_counter_evidence")
    network = _network_with(gas)
    memory = MemoryStore()
    memory.put_mechanism(gas, tier=1)
    journal = ResearchJournal(tmp_path / "journal.db")
    scheduler = ResearchScheduler(
        network, memory, _ReadOnlyGasAdapter(), journal,
        max_steps=3, max_agenda_questions=1,
        rng=np.random.default_rng(0))
    result = scheduler.run()
    assert result.blocked >= 1
    assert result.completed >= 1
    assert any(step["status"] != "blocked" for step in result.steps)
