"""Understanding benchmark: prediction is not enough.

Six tasks separate mechanistic understanding from a flexible predictor:

1. intervention extrapolation under confounding,
2. counterfactual correctness,
3. transfer to a shifted input regime,
4. composition of two laws,
5. calibration of "I do not know" out of distribution,
6. sample efficiency.

The prediction-only baseline is a polynomial regressor.  It is a legitimate
predictor; the point is that prediction alone fails tasks that require
intervention, abduction, composition, novelty awareness or sample efficiency.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from nia.causal import CausalGraph, LinearGaussianSCM
from nia.core import Entity, Law, Mechanism, ValidityCondition
from nia.core.network import MechanismNetwork
from nia.discovery.parametric import parametric_regression
from nia.expression import Binary, Const, Param, Unary, Var
from nia.metacognition import UnknownDetector
from nia.uncertainty import Gaussian


@dataclass
class TaskResult:
    name: str
    category: str
    mechanism_metric: float
    baseline_metric: float
    mechanism_passed: bool
    baseline_passed: bool
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "mechanism_metric": self.mechanism_metric,
            "baseline_metric": self.baseline_metric,
            "mechanism_passed": self.mechanism_passed,
            "baseline_passed": self.baseline_passed,
            "detail": dict(self.detail),
        }


class PredictionOnlyBaseline:
    """Polynomial least-squares predictor; no causal or uncertainty model."""

    def __init__(self, degree: int = 3) -> None:
        if degree < 0:
            raise ValueError("degree must be non-negative")
        self.degree = degree
        self.coefficients: np.ndarray | None = None

    def _features(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=float).reshape(-1)
        return np.column_stack([values ** power
                                for power in range(self.degree + 1)])

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PredictionOnlyBaseline":
        features = self._features(x)
        target = np.asarray(y, dtype=float).reshape(-1)
        self.coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coefficients is None:
            raise RuntimeError("baseline is not fitted")
        return np.asarray(self._features(x) @ self.coefficients, dtype=float)

    def unknown_rate(self, x: np.ndarray) -> float:
        return 0.0


def _normalized_rmse(prediction: np.ndarray,
                     truth: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=float)
    truth = np.asarray(truth, dtype=float)
    scale = float(np.std(truth))
    return float(np.sqrt(np.mean((prediction - truth) ** 2)) / (scale + 1e-12))


def _fit_linear_scm(data: dict[str, np.ndarray], graph: CausalGraph,
                    order: list[str]) -> LinearGaussianSCM:
    weights: dict[tuple[str, str], float] = {}
    noise: dict[str, float] = {}
    intercepts: dict[str, float] = {}
    for node in order:
        parents = sorted(graph.parents(node))
        design = np.column_stack(
            [np.ones(len(data[node]))] + [data[parent] for parent in parents])
        target = np.asarray(data[node], dtype=float)
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        intercepts[node] = float(coefficients[0])
        for index, parent in enumerate(parents):
            weights[(parent, node)] = float(coefficients[index + 1])
        noise[node] = float(np.std(target - design @ coefficients))
    return LinearGaussianSCM(graph, weights, noise, intercepts)


def _intervention_task(seed: int) -> TaskResult:
    rng = np.random.default_rng(seed)
    graph = CausalGraph(["U", "X", "Y"],
                        {("U", "X"), ("U", "Y"), ("X", "Y")})
    truth = LinearGaussianSCM(
        graph, {("U", "X"): 2.0, ("U", "Y"): 2.0, ("X", "Y"): 3.0},
        {"U": 1.0, "X": 0.5, "Y": 0.5})
    data = truth.sample(500, rng)
    fitted = _fit_linear_scm(data, graph, truth.topological_order())
    index = {node: position for position, node in enumerate(graph.nodes)}
    grid = np.linspace(-1.0, 1.0, 11)
    true_mean = np.array([
        truth.interventional_distribution({"X": float(value)}).mean()[index["Y"]]
        for value in grid])
    mechanism_mean = np.array([
        fitted.interventional_distribution({"X": float(value)}).mean()[index["Y"]]
        for value in grid])
    baseline = PredictionOnlyBaseline(degree=2).fit(data["X"], data["Y"])
    baseline_mean = baseline.predict(grid)
    mechanism_error = _normalized_rmse(mechanism_mean, true_mean)
    baseline_error = _normalized_rmse(baseline_mean, true_mean)
    return TaskResult(
        "intervention_extrapolation", "understanding",
        mechanism_error, baseline_error,
        mechanism_error < 0.10, baseline_error < 0.10,
        {"true_slope": 3.0, "baseline_slope": float(
            np.polyfit(data["X"], data["Y"], 1)[0])})


def _counterfactual_task(seed: int) -> TaskResult:
    rng = np.random.default_rng(seed + 1)
    graph = CausalGraph(["U", "X", "Y"],
                        {("U", "X"), ("U", "Y"), ("X", "Y")})
    truth = LinearGaussianSCM(
        graph, {("U", "X"): 2.0, ("U", "Y"): 2.0, ("X", "Y"): 3.0},
        {"U": 1.0, "X": 0.5, "Y": 0.5})
    data = truth.sample(500, rng)
    fitted = _fit_linear_scm(data, graph, truth.topological_order())
    evidence = {"X": 1.0, "Y": 7.0}
    intervention = {"X": 2.0}
    true_value = truth.counterfactual_point(evidence, intervention)["Y"]
    mechanism_value = fitted.counterfactual_point(evidence, intervention)["Y"]
    baseline = PredictionOnlyBaseline(degree=2).fit(data["X"], data["Y"])
    baseline_value = float(baseline.predict(np.array([2.0]))[0])
    mechanism_error = abs(mechanism_value - true_value) / max(abs(true_value), 1.0)
    baseline_error = abs(baseline_value - true_value) / max(abs(true_value), 1.0)
    return TaskResult(
        "counterfactual_correctness", "understanding",
        mechanism_error, baseline_error,
        mechanism_error < 0.05, baseline_error < 0.05,
        {"true_value": true_value, "mechanism_value": mechanism_value,
         "baseline_value": baseline_value})


def _transfer_task(seed: int) -> TaskResult:
    rng = np.random.default_rng(seed + 2)
    source_x = rng.uniform(0.0, 1.0, 40)
    source_y = 2.0 * source_x + 1.0 + rng.normal(0.0, 0.01, source_x.size)
    target_x = rng.uniform(10.0, 11.0, 40)
    target_y = 2.0 * target_x + 1.0 + rng.normal(0.0, 0.01, target_x.size)
    model = parametric_regression(
        {"x": source_x}, source_y, max_params=3)[0]
    mechanism_prediction = model.predict({"x": target_x})
    baseline = PredictionOnlyBaseline(degree=5).fit(source_x, source_y)
    baseline_prediction = baseline.predict(target_x)
    mechanism_error = _normalized_rmse(mechanism_prediction, target_y)
    baseline_error = _normalized_rmse(baseline_prediction, target_y)
    return TaskResult(
        "transfer_to_shifted_regime", "understanding",
        mechanism_error, baseline_error,
        mechanism_error < 0.20, baseline_error < 0.20,
        {"source_expression": str(model.expr)})


def _composition_task(seed: int) -> TaskResult:
    rng = np.random.default_rng(seed + 3)
    x = np.linspace(0.2, 3.0, 140)
    u = x ** 2
    z = np.sin(u) + rng.normal(0.0, 0.01, x.size)
    square = Mechanism(
        id="square", name="square", domain="benchmark",
        entities=[Entity("x"), Entity("u")],
        laws=[Law("square", ["x"], ["u"],
                  {"u": Binary("mul", Param("a"),
                               Binary("pow", Var("x"), Const(2.0)))},
                  {"a": Gaussian([1.0], [[1e-9]])})],
        causal_edges=[("x", "u")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 3.0)])
    sine = Mechanism(
        id="sine", name="sine", domain="benchmark",
        entities=[Entity("u"), Entity("z")],
        laws=[Law("sine", ["u"], ["z"],
                  {"z": Binary("mul", Param("b"), Unary("sin", Var("u")))},
                  {"b": Gaussian([1.0], [[1e-9]])})],
        causal_edges=[("u", "z")],
        validity_conditions=[ValidityCondition.in_range("u", 0.0, 9.0)])
    network = MechanismNetwork()
    network.add(square)
    network.add(sine)
    composite = network.compose("composite", "composite", ["square", "sine"])
    train = np.arange(0, x.size, 2)
    test = np.arange(1, x.size, 2)
    mechanism_prediction = np.array([
        composite.predict({"x": float(x[index])}).values["z"]
        for index in test])
    baseline = PredictionOnlyBaseline(degree=5).fit(x[train], z[train])
    baseline_prediction = baseline.predict(x[test])
    mechanism_error = _normalized_rmse(mechanism_prediction, z[test])
    baseline_error = _normalized_rmse(baseline_prediction, z[test])
    return TaskResult(
        "composition_of_two_laws", "understanding",
        mechanism_error, baseline_error,
        mechanism_error < 0.05, baseline_error < 0.05,
        {"composite_laws": len(composite.laws)})


def _calibration_task(seed: int) -> TaskResult:
    rng = np.random.default_rng(seed + 4)
    train = rng.uniform(0.0, 1.0, 120)
    in_distribution = rng.uniform(0.0, 1.0, 120)
    out_of_distribution = rng.uniform(10.0, 11.0, 120)
    detector = UnknownDetector(
        alpha=0.01, epistemic_threshold=1.0).fit(train.reshape(-1, 1))
    known_rate = sum(
        region.status == "known"
        for region in detector.detect(in_distribution.reshape(-1, 1))
    ) / in_distribution.size
    unknown_rate = sum(
        region.status == "unknown"
        for region in detector.detect(out_of_distribution.reshape(-1, 1))
    ) / out_of_distribution.size
    baseline = PredictionOnlyBaseline(degree=2).fit(
        train, 2.0 * train + 1.0)
    baseline_unknown = baseline.unknown_rate(out_of_distribution)
    mechanism_metric = float(min(known_rate, unknown_rate))
    return TaskResult(
        "calibration_of_unknown", "understanding",
        mechanism_metric, baseline_unknown,
        known_rate >= 0.8 and unknown_rate >= 0.8,
        baseline_unknown >= 0.8,
        {"in_distribution_known_rate": known_rate,
         "out_of_distribution_unknown_rate": unknown_rate})


def _sample_efficiency_task(seed: int) -> TaskResult:
    rng = np.random.default_rng(seed + 5)
    train_x = rng.uniform(0.0, 1.0, 6)
    train_y = 2.0 * train_x + 1.0 + rng.normal(0.0, 0.01, train_x.size)
    test_x = rng.uniform(0.0, 1.0, 200)
    test_y = 2.0 * test_x + 1.0
    model = parametric_regression(
        {"x": train_x}, train_y, max_params=3)[0]
    mechanism_prediction = model.predict({"x": test_x})
    baseline = PredictionOnlyBaseline(degree=5).fit(train_x, train_y)
    baseline_prediction = baseline.predict(test_x)
    mechanism_error = _normalized_rmse(mechanism_prediction, test_y)
    baseline_error = _normalized_rmse(baseline_prediction, test_y)
    return TaskResult(
        "sample_efficiency", "understanding",
        mechanism_error, baseline_error,
        mechanism_error < 0.05, baseline_error < 0.05,
        {"training_rows": int(train_x.size)})


TASKS: tuple[Callable[[int], TaskResult], ...] = (
    _intervention_task,
    _counterfactual_task,
    _transfer_task,
    _composition_task,
    _calibration_task,
    _sample_efficiency_task,
)


def run(seed: int = 0) -> dict[str, Any]:
    results = [task(seed) for task in TASKS]
    mechanism_passed = sum(result.mechanism_passed for result in results)
    baseline_passed = sum(result.baseline_passed for result in results)
    total = len(results)
    mechanism_score = mechanism_passed / total
    baseline_score = baseline_passed / total
    passed = (
        mechanism_passed == total
        and baseline_passed <= 1
        and mechanism_score > baseline_score
    )
    return {
        "task": "understanding_vs_prediction",
        "seed": seed,
        "passed": passed,
        "mechanism_score": mechanism_score,
        "baseline_score": baseline_score,
        "mechanism_passed": mechanism_passed,
        "baseline_passed": baseline_passed,
        "total_tasks": total,
        "tasks": [result.to_dict() for result in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.understanding_bench",
        description="Run the understanding-vs-prediction benchmark.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("understanding_bench.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = run(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(f"{status} {report['task']}: "
              f"mechanism={report['mechanism_passed']}/{report['total_tasks']} "
              f"baseline={report['baseline_passed']}/{report['total_tasks']}")
        for task in report["tasks"]:
            print(f"  {'PASS' if task['mechanism_passed'] else 'FAIL'} "
                  f"{task['name']}: mechanism={task['mechanism_metric']:.4g} "
                  f"baseline={task['baseline_metric']:.4g}")
        print(f"wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
