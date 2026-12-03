import json

import numpy as np
import pytest

from nia.data import (
    ColumnSpec,
    DatasetSchema,
    JsonRecordsLayout,
    read_json_records_bytes,
)
from nia.data.remote import RemotePolicy, fetch_dataset


def _schema() -> DatasetSchema:
    return DatasetSchema(
        name="toy", target="y",
        columns=[ColumnSpec("x", "m", "input"),
                 ColumnSpec("y", "m", "target", 0.0, 1000000.0)])


def test_nested_records_and_field_map():
    body = json.dumps({
        "value": [
            {"TimeDim": 2020, "NumericValue": 75.2},
            {"TimeDim": 2021, "NumericValue": 76.1},
        ]
    }).encode("utf-8")
    layout = JsonRecordsLayout(
        record_path="value",
        field_map={"x": "TimeDim", "y": "NumericValue"})
    dataset = read_json_records_bytes(body, _schema(), layout)
    assert np.allclose(dataset.data["x"], [2020.0, 2021.0])
    assert np.allclose(dataset.data["y"], [75.2, 76.1])


def test_nested_dot_paths():
    body = json.dumps({
        "results": [
            {"sequence": {"length": 16, "molWeight": 2175}},
            {"sequence": {"length": 788, "molWeight": 85397}},
        ]
    }).encode("utf-8")
    layout = JsonRecordsLayout(
        record_path="results",
        field_map={"x": "sequence.length", "y": "sequence.molWeight"})
    dataset = read_json_records_bytes(body, _schema(), layout)
    assert dataset.n_rows == 2
    assert np.allclose(dataset.data["y"], [2175.0, 85397.0])


def test_missing_rows_are_rejected_or_skipped():
    body = json.dumps({
        "value": [{"a": 1, "b": 2}, {"a": 3}]
    }).encode("utf-8")
    layout = JsonRecordsLayout(
        record_path="value", field_map={"x": "a", "y": "b"})
    with pytest.raises(ValueError):
        read_json_records_bytes(body, _schema(), layout)
    skipped = read_json_records_bytes(
        body, _schema(),
        JsonRecordsLayout(record_path="value",
                          field_map={"x": "a", "y": "b"},
                          skip_missing_rows=True))
    assert skipped.n_rows == 1
    assert skipped.metadata["dropped_rows"] == 1


class FakeTransport:
    def __init__(self, body: bytes, content_type: str = "application/json") -> None:
        self.body = body
        self.content_type = content_type
        self.calls = 0

    def fetch(self, url: str, timeout_seconds: float,
              max_bytes: int) -> tuple[str, dict[str, str], bytes]:
        self.calls += 1
        return url, {"content-type": self.content_type}, self.body


def test_fetch_dataset_uses_json_layout():
    body = json.dumps({"value": [{"a": 1, "b": 2}]}).encode("utf-8")
    transport = FakeTransport(body)
    policy = RemotePolicy(allowed_hosts=frozenset({"data.example.org"}))
    result = fetch_dataset(
        "https://data.example.org/api.json", _schema(), policy,
        transport=transport,
        json_layout=JsonRecordsLayout(
            record_path="value", field_map={"x": "a", "y": "b"}))
    assert result.dataset.n_rows == 1
    assert np.allclose(result.dataset.data["y"], [2.0])
    assert transport.calls == 1
