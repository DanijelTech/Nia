"""Ground-truth and temporal leakage checks for real datasets.

A model can look excellent for the wrong reason: the target may be copied into
an input, or a random split may train on the future and test on the past.
These checks make both failures explicit before any model is fitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .dataset import Dataset
from .schema import DatasetSchema


@dataclass
class LeakageFinding:
    kind: str
    message: str
    columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "message": self.message,
                "columns": list(self.columns)}


@dataclass
class LeakageReport:
    findings: list[LeakageFinding] = field(default_factory=list)
    checks: int = 0

    @property
    def passed(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": self.checks,
                "findings": [f.to_dict() for f in self.findings]}


def check_schema_leakage(schema: DatasetSchema,
                         forbidden_columns: set[str] | None = None) -> list[LeakageFinding]:
    forbidden = set(forbidden_columns or set())
    target = schema.target
    findings: list[LeakageFinding] = []
    for spec in schema.columns:
        if spec.role != "input":
            continue
        name = spec.name
        if name in forbidden:
            findings.append(LeakageFinding(
                "forbidden_input",
                f"input {name!r} is explicitly forbidden as a predictor", [name]))
        elif name == target or name.startswith(target + "_") or name.endswith("_" + target):
            findings.append(LeakageFinding(
                "target_name_leakage",
                f"input {name!r} looks derived from target {target!r}", [name]))
    return findings


def check_perfect_correlation(dataset: Dataset,
                              threshold: float = 0.999) -> list[LeakageFinding]:
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must lie in (0, 1]")
    target = dataset.target()
    target_std = float(np.std(target))
    findings: list[LeakageFinding] = []
    if target_std == 0.0:
        return findings
    for name in dataset.inputs():
        values = dataset.column(name)
        if float(np.std(values)) == 0.0:
            continue
        corr = float(np.corrcoef(values, target)[0, 1])
        if abs(corr) >= threshold:
            findings.append(LeakageFinding(
                "perfect_correlation",
                f"input {name!r} is almost perfectly correlated with the target "
                f"(r={corr:.6g}); this is likely target leakage", [name]))
    return findings


def check_temporal_leakage(dataset: Dataset, time_column: str,
                           train_indices: np.ndarray,
                           test_indices: np.ndarray) -> list[LeakageFinding]:
    if time_column not in dataset.data:
        raise KeyError(f"dataset has no time column {time_column!r}")
    times = dataset.column(time_column)
    train_times = times[np.asarray(train_indices, dtype=int)]
    test_times = times[np.asarray(test_indices, dtype=int)]
    if train_times.size == 0 or test_times.size == 0:
        raise ValueError("temporal leakage check needs non-empty train and test sets")
    findings: list[LeakageFinding] = []
    if float(np.max(train_times)) >= float(np.min(test_times)):
        findings.append(LeakageFinding(
            "temporal_leakage",
            "training set contains times at or after the earliest test time "
            f"(max train={np.max(train_times):g}, min test={np.min(test_times):g})",
            [time_column]))
    return findings


def run_leakage_checks(
    dataset: Dataset,
    train_indices: np.ndarray | None = None,
    test_indices: np.ndarray | None = None,
    forbidden_columns: set[str] | None = None,
    correlation_threshold: float = 0.999,
) -> LeakageReport:
    """Run all applicable leakage checks and count each check performed."""
    findings = check_schema_leakage(dataset.schema, forbidden_columns)
    checks = 1
    findings.extend(check_perfect_correlation(dataset, correlation_threshold))
    checks += len(dataset.inputs())
    time_column = dataset.schema.time_column()
    if time_column is not None and train_indices is not None and test_indices is not None:
        findings.extend(check_temporal_leakage(
            dataset, time_column, train_indices, test_indices))
        checks += 1
    return LeakageReport(findings, checks)
