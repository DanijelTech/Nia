"""Independent evaluation on real measurements.

The other benchmarks are internal: they use synthetic domains whose true law
is known to the harness.  This benchmark uses the bundled real measurements
(``trees`` and ``airfoil``) and compares the induced mechanism against two
independent baselines: the training mean and ordinary least squares.  It does
not tune anything on the test split.

The gate is deliberately asymmetric.  ``trees`` must pass every criterion.
``airfoil`` is a known hard dataset: the bounded grammar is allowed to fail,
but it must still beat the constant baseline and the report must say so.  A
silent success on a dataset that does not beat the baseline is a failure.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.data import Dataset, load_dataset
from nia.discovery.symbolic import (
    SymbolicModel, classify_form, symbolic_regression_candidates,
)
from nia.metacognition.calibration import SplitConformal
from nia.research.falsification import falsify_against_data
from nia.uncertainty import Distribution


@dataclass
class ExternalTaskResult:
    dataset: str
    target: str
    rows: int
    mechanism_rmse: float
    linear_rmse: float
    constant_rmse: float
    r2: float
    conformal_coverage: float
    falsification_passed: bool
    expression: str
    beats_constant: bool
    within_linear_tolerance: bool
    coverage_ok: bool
    passed: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "target": self.target,
            "rows": self.rows,
            "mechanism_rmse": self.mechanism_rmse,
            "linear_rmse": self.linear_rmse,
            "constant_rmse": self.constant_rmse,
            "r2": self.r2,
            "conformal_coverage": self.conformal_coverage,
            "falsification_passed": self.falsification_passed,
            "expression": self.expression,
            "beats_constant": self.beats_constant,
            "within_linear_tolerance": self.within_linear_tolerance,
            "coverage_ok": self.coverage_ok,
            "passed": self.passed,
            "notes": list(self.notes),
        }


@dataclass
class ExternalBenchResult:
    tasks: list[ExternalTaskResult]
    passed: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks": [task.to_dict() for task in self.tasks],
            "passed": self.passed,
            "notes": list(self.notes),
        }


def _mechanism_from_model(dataset: Dataset, model: SymbolicModel,
                          train: Dataset) -> Mechanism:
    inputs = dataset.inputs()
    target = dataset.schema.target
    parameters: dict[str, Distribution] = {}
    if model.param_name in model.expr.parameters():
        parameters[model.param_name] = model.parameter_distribution()
    law = Law(
        f"{dataset.name}_external_law", inputs, [target],
        {target: model.expr}, parameters,
        form=classify_form(model.expr), description=str(model.expr))
    conditions = []
    for name in inputs:
        values = np.asarray(train.column(name), dtype=float)
        low = float(np.min(values))
        high = float(np.max(values))
        if high > low:
            conditions.append(ValidityCondition.in_range(name, low, high))
        else:
            conditions.append(ValidityCondition.in_range(
                name, low - 1.0, high + 1.0))
    return Mechanism(
        id=f"external_{dataset.name}",
        name=f"external model for {dataset.name}",
        domain="external_real_data",
        description="Induced from the training split of a real measurement.",
        entities=[Entity(name) for name in [*inputs, target]],
        laws=[law],
        causal_edges=[(name, target) for name in inputs],
        validity_conditions=conditions,
        limitations=["evaluated on a held-out real measurement split"],
    )


def _linear_baseline(train: Dataset, test: Dataset) -> float:
    inputs = train.inputs()
    design = np.column_stack(
        [np.ones(train.n_rows)] + [train.column(name) for name in inputs])
    coefficient, *_ = np.linalg.lstsq(design, train.target(), rcond=None)
    test_design = np.column_stack(
        [np.ones(test.n_rows)] + [test.column(name) for name in inputs])
    residual = test_design @ coefficient - test.target()
    return float(np.sqrt(np.mean(residual ** 2)))


def _constant_baseline(train: Dataset, test: Dataset) -> float:
    mean = float(np.mean(train.target()))
    residual = np.asarray(test.target(), dtype=float) - mean
    return float(np.sqrt(np.mean(residual ** 2)))


def evaluate_dataset(dataset: Dataset) -> ExternalTaskResult:
    target = dataset.schema.target
    train, validation, test = dataset.stratified_split(target)
    inputs = dataset.inputs()
    variables = {name: np.asarray(train.column(name), dtype=float)
                 for name in inputs}
    models = symbolic_regression_candidates(
        variables, train.target(), max_nodes=3, cap=400)
    if not models:
        raise RuntimeError(
            f"external benchmark found no admissible model for {dataset.name}")
    model = models[0]
    test_variables = {name: np.asarray(test.column(name), dtype=float)
                      for name in inputs}
    prediction = np.asarray(model.predict(test_variables), dtype=float)
    observed = np.asarray(test.target(), dtype=float)
    mechanism_rmse = float(np.sqrt(np.mean((prediction - observed) ** 2)))
    linear_rmse = _linear_baseline(train, test)
    constant_rmse = _constant_baseline(train, test)
    ss_res = float(np.sum((observed - prediction) ** 2))
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    validation_variables = {
        name: np.asarray(validation.column(name), dtype=float)
        for name in inputs
    }
    validation_prediction = np.asarray(
        model.predict(validation_variables), dtype=float)
    conformal = SplitConformal().calibrate(
        validation.target(), validation_prediction)
    coverage = conformal.empirical_coverage(observed, prediction, 0.9)
    mechanism = _mechanism_from_model(dataset, model, train)
    test_scale = float(np.std(observed))
    falsification = falsify_against_data(
        mechanism, test.data, target, threshold=0.5,
        error_scale=test_scale if test_scale > 0.0 else 1.0)
    beats_constant = mechanism_rmse < constant_rmse
    within_linear = mechanism_rmse <= 1.10 * linear_rmse
    if test.n_rows < 30:
        coverage_ok = 0.75 <= coverage <= 0.99
        coverage_note = (
            "small test split: conformal coverage band is widened to "
            "[0.75, 0.99]")
    else:
        coverage_ok = 0.82 <= coverage <= 0.98
        coverage_note = "conformal coverage band is [0.82, 0.98]"
    passed = bool(beats_constant and within_linear and coverage_ok
                  and falsification.passed)
    notes = [coverage_note]
    if not within_linear:
        notes.append(
            "mechanism RMSE exceeds 110% of the independent OLS baseline")
    if not falsification.passed:
        notes.append(
            "holdout falsification failed; the bounded grammar is inadequate "
            "for this dataset")
    return ExternalTaskResult(
        dataset=dataset.name,
        target=target,
        rows=dataset.n_rows,
        mechanism_rmse=mechanism_rmse,
        linear_rmse=linear_rmse,
        constant_rmse=constant_rmse,
        r2=float(r2),
        conformal_coverage=float(coverage),
        falsification_passed=bool(falsification.passed),
        expression=str(model.expr),
        beats_constant=bool(beats_constant),
        within_linear_tolerance=bool(within_linear),
        coverage_ok=bool(coverage_ok),
        passed=passed,
        notes=notes,
    )


def run_external_bench(datasets: tuple[str, ...] = ("trees", "airfoil")
                       ) -> ExternalBenchResult:
    tasks = [evaluate_dataset(load_dataset(name)) for name in datasets]
    by_name = {task.dataset: task for task in tasks}
    if "trees" not in by_name:
        raise ValueError("the external gate requires the 'trees' dataset")
    trees = by_name["trees"]
    notes: list[str] = []
    passed = trees.passed
    if not trees.passed:
        notes.append("trees failed the external gate")
    if "airfoil" in by_name:
        airfoil = by_name["airfoil"]
        if not airfoil.beats_constant:
            passed = False
            notes.append(
                "airfoil does not beat the constant baseline; the report is "
                "not an honest failure")
        elif not airfoil.passed:
            notes.append(
                "airfoil is reported as a known grammar limitation, not as a "
                "success")
    return ExternalBenchResult(tasks=tasks, passed=passed, notes=notes)


def _load_baseline(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"external baseline {path} is missing; run the benchmark once "
            "and commit the generated baseline")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"external baseline {path} must be a JSON object")
    return payload


def check_against_baseline(result: ExternalBenchResult,
                           baseline: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if not result.passed:
        problems.append("external benchmark did not pass")
    recorded = baseline.get("tasks", {})
    for task in result.tasks:
        previous = recorded.get(task.dataset)
        if previous is None:
            problems.append(f"baseline has no entry for {task.dataset}")
            continue
        ceiling = float(previous["mechanism_rmse"]) * 1.10
        if task.mechanism_rmse > ceiling:
            problems.append(
                f"{task.dataset} mechanism RMSE {task.mechanism_rmse:.6g} "
                f"exceeds the committed ceiling {ceiling:.6g}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.external_bench",
        description="Independent evaluation on real measurements.")
    parser.add_argument("--check", action="store_true",
                        help="compare with the committed baseline")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("external_bench.json"))
    parser.add_argument("--baseline", type=Path,
                        default=Path(__file__).with_name("external_baseline.json"))
    parser.add_argument("--write-baseline", action="store_true",
                        help="write the current result as the baseline")
    args = parser.parse_args(argv)
    result = run_external_bench()
    payload = result.to_dict()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if args.write_baseline:
        baseline = {
            "schema_version": 1,
            "tasks": {
                task.dataset: {
                    "mechanism_rmse": task.mechanism_rmse,
                    "linear_rmse": task.linear_rmse,
                    "constant_rmse": task.constant_rmse,
                    "conformal_coverage": task.conformal_coverage,
                }
                for task in result.tasks
            },
        }
        args.baseline.write_text(
            json.dumps(baseline, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    problems: list[str] = []
    if args.check:
        problems = check_against_baseline(result, _load_baseline(args.baseline))
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for task in result.tasks:
            status = "PASS" if task.passed else "FAIL"
            print(
                f"{status} {task.dataset}: mechanism RMSE "
                f"{task.mechanism_rmse:.4g}, OLS {task.linear_rmse:.4g}, "
                f"constant {task.constant_rmse:.4g}, coverage "
                f"{task.conformal_coverage:.3f}, falsification "
                f"{task.falsification_passed}")
        for note in result.notes:
            print(f"note: {note}")
        for problem in problems:
            print(f"regression: {problem}")
        print(f"external benchmark {'passed' if result.passed and not problems else 'failed'}")
        print(f"wrote {args.output}")
    return 0 if result.passed and not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
