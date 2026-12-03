"""Cross-source evaluation: transfer a mechanism to another dataset.

A mechanism is only useful if it acts beyond the rows that produced it.  This
module predicts a dataset's target with an existing mechanism and compares the
normalized error with a constant baseline, so a transfer that merely repeats
the mean is visible instead of being mistaken for understanding.
"""
from __future__ import annotations

import numpy as np

from ..core.mechanism import Mechanism
from ..optimize.objective import normalized_rmse
from .dataset import Dataset


def transfer_error(mechanism: Mechanism,
                   dataset: Dataset) -> dict[str, float | bool | int | str]:
    """Evaluate ``mechanism`` on ``dataset`` and report error versus baseline."""
    target = dataset.schema.target
    outputs = {name for law in mechanism.laws for name in law.outputs}
    if target not in outputs:
        raise ValueError(
            f"mechanism {mechanism.id!r} does not predict {target!r}")
    inputs = sorted({name for law in mechanism.laws for name in law.inputs})
    missing = [name for name in inputs if name not in dataset.data]
    if missing:
        raise ValueError(f"dataset is missing mechanism inputs {missing}")

    predicted = np.empty(dataset.n_rows, dtype=float)
    invalid_rows = 0
    for index in range(dataset.n_rows):
        point = {name: float(dataset.data[name][index]) for name in inputs}
        prediction = mechanism.predict(point)
        if target not in prediction.values:
            raise ValueError(
                f"mechanism {mechanism.id!r} produced no {target!r} prediction")
        predicted[index] = float(prediction.values[target])
        if not prediction.valid:
            invalid_rows += 1

    actual = dataset.data[target]
    error = float(normalized_rmse(actual, predicted))
    baseline = np.full(dataset.n_rows, float(np.mean(actual)), dtype=float)
    baseline_error = float(normalized_rmse(actual, baseline))
    return {
        "mechanism": mechanism.id,
        "target": target,
        "n_rows": dataset.n_rows,
        "normalized_rmse": error,
        "baseline_normalized_rmse": baseline_error,
        "improved": bool(error < baseline_error),
        "invalid_rows": invalid_rows,
        "valid": invalid_rows == 0,
    }
