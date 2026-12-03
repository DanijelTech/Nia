import numpy as np
import pytest

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.data import ColumnSpec, Dataset, DatasetSchema
from nia.data.crosscheck import transfer_error
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _mechanism() -> Mechanism:
    law = Law(
        "toy_law", ["x"], ["y"],
        {"y": Binary("mul", Param("a"), Var("x"))},
        {"a": Gaussian([2.0], [[0.01]])})
    return Mechanism(
        id="toy_mechanism", name="toy", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[law], causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 5.0)],
    )


def _schema() -> DatasetSchema:
    return DatasetSchema(
        name="toy",
        columns=[ColumnSpec("x", "m", "input", 0.0, 10.0),
                 ColumnSpec("y", "m", "target")],
        target="y",
    )


def _dataset(multiplier: float, x: np.ndarray | None = None) -> Dataset:
    values = np.linspace(0.0, 4.0, 10) if x is None else x
    return Dataset(
        name="toy", schema=_schema(),
        data={"x": values, "y": multiplier * values})


def test_transfer_error_is_zero_for_the_induced_relation():
    report = transfer_error(_mechanism(), _dataset(2.0))
    assert report["normalized_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert report["improved"] is True
    assert report["valid"] is True
    assert report["invalid_rows"] == 0
    assert report["n_rows"] == 10


def test_transfer_error_reports_a_mismatched_relation():
    report = transfer_error(_mechanism(), _dataset(3.0))
    assert report["normalized_rmse"] > 0.0
    assert "baseline_normalized_rmse" in report


def test_transfer_error_marks_rows_outside_the_validity_region():
    values = np.array([0.0, 1.0, 9.0])
    report = transfer_error(_mechanism(), _dataset(2.0, values))
    assert report["invalid_rows"] == 1
    assert report["valid"] is False


def test_transfer_error_rejects_a_mismatched_target_or_missing_input():
    dataset = Dataset(
        name="toy", schema=DatasetSchema(
            name="toy", target="z",
            columns=[ColumnSpec("x", "m", "input"),
                     ColumnSpec("z", "m", "target")]),
        data={"x": np.array([1.0, 2.0]), "z": np.array([1.0, 2.0])})
    with pytest.raises(ValueError):
        transfer_error(_mechanism(), dataset)
