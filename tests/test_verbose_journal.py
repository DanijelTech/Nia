import json
from datetime import datetime, timezone
from io import StringIO

from nia.logging import VerboseJournal


def test_verbose_journal_writes_human_and_jsonl(tmp_path):
    stream = StringIO()
    path = tmp_path / "verbose.log"
    journal = VerboseJournal(
        path=path, stream=stream,
        clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    journal.start_cycle(3)
    record = journal.step({
        "kind": "derive_predictions", "target": "toy",
        "status": "completed", "summary": "derived one prediction",
        "approved": True, "evidence_id": "ev_1"})
    assert record.cycle == 3
    assert "derive_predictions" in stream.getvalue()

    journal.understanding({
        "mechanisms": 2, "evidence_items": 3, "predictions": 1,
        "supported_predictions": 0, "refuted_predictions": 1,
        "inconclusive_predictions": 0,
        "mean_parameter_relative_uncertainty": 0.1})
    journal.close()

    human = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(human) == 2
    jsonl = path.with_suffix(".jsonl").read_text(encoding="utf-8")
    payloads = [json.loads(line) for line in jsonl.strip().splitlines()]
    assert payloads[0]["phase"] == "step"
    assert payloads[0]["structured"]["step"]["kind"] == "derive_predictions"
    assert payloads[1]["structured"]["snapshot"]["mechanisms"] == 2


def test_verbose_journal_rejects_negative_cycle():
    journal = VerboseJournal(stream=StringIO())
    try:
        journal.start_cycle(-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative cycle must be rejected")


def test_verbose_journal_caps_in_memory_records():
    journal = VerboseJournal(stream=StringIO(), max_records=2)
    journal.record("a", "one", None, "first")
    journal.record("b", "two", None, "second")
    journal.record("c", "three", None, "third")
    assert [record.phase for record in journal.records] == ["b", "c"]
