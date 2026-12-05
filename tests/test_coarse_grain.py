import numpy as np
import pytest

from nia.core import (
    CoarseGraining, Entity, Law, Mechanism, ValidityCondition,
    aggregate_columns, coarse_grain_mechanisms,
)
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _micro(name: str, input_name: str, coefficient: float) -> Mechanism:
    return Mechanism(
        id=name, name=name, domain="micro",
        entities=[Entity(input_name), Entity(f"y_{name}")],
        laws=[Law(name, [input_name], [f"y_{name}"],
                  {f"y_{name}": Binary("mul", Param("a"), Var(input_name))},
                  {"a": Gaussian([coefficient], [[1e-9]])})],
        causal_edges=[(input_name, f"y_{name}")],
        validity_conditions=[ValidityCondition.in_range(input_name, 0.0, 10.0)])


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 5.0, 80)
    x2 = rng.uniform(0.0, 5.0, 80)
    return {
        "x1": x1, "x2": x2,
        "y_1": 2.0 * x1, "y_2": 2.0 * x2,
    }


def test_aggregate_columns_sum_and_mean():
    data = _data()
    groups = {"X": ("x1", "x2"), "Y": ("y_1", "y_2")}
    summed = aggregate_columns(data, groups, "sum")
    assert summed["X"] == pytest.approx(data["x1"] + data["x2"])
    averaged = aggregate_columns(data, groups, "mean")
    assert averaged["Y"] == pytest.approx((data["y_1"] + data["y_2"]) / 2.0)


def test_coarse_graining_derives_macro_law():
    data = _data()
    first = _micro("m1", "x1", 2.0)
    second = _micro("m2", "x2", 2.0)
    result = coarse_grain_mechanisms(
        [first, second], data, "Y", ["X"],
        {"X": ("x1", "x2"), "Y": ("y_1", "y_2")},
        aggregation="sum")
    assert result.accepted
    mechanism = result.mechanism
    assert mechanism is not None
    assert mechanism.derived_from == ["m1", "m2"]
    assert mechanism.abstraction_level == 1
    assert mechanism.validate() == []
    prediction = mechanism.predict({"X": 3.0})
    assert prediction.valid
    assert prediction.values["Y"] == pytest.approx(6.0, rel=0.02)
    assert result.rows == 80
    assert result.model is not None


def test_coarse_graining_reports_too_few_rows():
    data = _data()
    first = _micro("m1", "x1", 2.0)
    second = _micro("m2", "x2", 2.0)
    result = coarse_grain_mechanisms(
        [first, second], data, "Y", ["X"],
        {"X": ("x1", "x2"), "Y": ("y_1", "y_2")}, min_rows=1000)
    assert not result.accepted
    assert result.mechanism is None
    assert "min_rows" in result.notes[0]


def test_coarse_graining_rejects_duplicate_micro_columns():
    with pytest.raises(ValueError):
        CoarseGraining({"X": ("x1", "x2"), "Z": ("x2",)})


def test_coarse_graining_leaves_unit_map_empty_for_mixed_units():
    data = _data()
    first = _micro("m1", "x1", 2.0)
    second = _micro("m2", "x2", 2.0)
    first.unit_map = {"x1": "m", "y_1": "m"}
    second.unit_map = {"x2": "s", "y_2": "s"}
    result = coarse_grain_mechanisms(
        [first, second], data, "Y", ["X"],
        {"X": ("x1", "x2"), "Y": ("y_1", "y_2")})
    assert result.accepted
    assert result.mechanism is not None
    assert result.mechanism.unit_map == {}
    assert any("unit" in note for note in result.notes)
