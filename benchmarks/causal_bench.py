"""Phase 3 benchmark: nonlinear SCM, counterfactuals and identification."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nia.causal import (
    CausalGraph, InvertibleSCM, NonlinearSCM, fit_invertible_scm,
    fit_nonlinear_scm, front_door_effect_from_data, front_door_sets,
    instrumental_variable_effect, instrumental_variables,
    linear_omitted_bias_bounds,
)
from nia.expression import Binary, Const, Unary, Var


@dataclass
class CausalTaskResult:
    name: str
    metric: str
    value: float
    threshold: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "metric": self.metric, "value": self.value,
                "threshold": self.threshold, "passed": self.passed,
                "details": self.details}


@dataclass
class CausalBenchResult:
    seed: int
    tasks: list[CausalTaskResult] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        total = len(self.tasks)
        passed = sum(1 for task in self.tasks if task.passed)
        return {"total": total, "passed": passed, "failed": total - passed,
                "pass_rate": passed / total if total else 0.0}

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "summary": self.summary(),
                "tasks": [task.to_dict() for task in self.tasks]}


def _true_scm() -> NonlinearSCM:
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    return NonlinearSCM(graph, {"X": Const(0.0), "Y": Unary("sin", Var("X"))},
                        {"X": 1.0, "Y": 0.1})


def _nonlinear_intervention(seed: int) -> CausalTaskResult:
    true = _true_scm()
    data = true.sample(3000, np.random.default_rng(seed))
    fitted = fit_nonlinear_scm(data, true.graph, max_params=3)
    truth = true.interventional_mean(
        {"X": 0.7}, n_samples=20000, rng=np.random.default_rng(seed + 1))
    estimate = fitted.interventional_mean(
        {"X": 0.7}, n_samples=20000, rng=np.random.default_rng(seed + 1))
    error = abs(estimate["Y"] - truth["Y"])
    return CausalTaskResult(
        "nonlinear_intervention", "interventional_mean_error", error, 0.05,
        error <= 0.05,
        {"true_mean": truth["Y"], "fitted_mean": estimate["Y"],
         "fitted_equation": str(fitted.equations["Y"])})


def _nonlinear_counterfactual(seed: int) -> CausalTaskResult:
    true = _true_scm()
    data = true.sample(3000, np.random.default_rng(seed))
    fitted = fit_nonlinear_scm(data, true.graph, max_params=3)
    truth = true.counterfactual_point(
        {"X": 0.5}, {"X": 1.0}, n_samples=20000,
        rng=np.random.default_rng(seed + 1))
    estimate = fitted.counterfactual_point(
        {"X": 0.5}, {"X": 1.0}, n_samples=20000,
        rng=np.random.default_rng(seed + 1))
    error = abs(estimate["Y"] - truth["Y"])
    return CausalTaskResult(
        "nonlinear_counterfactual", "counterfactual_mean_error", error, 0.05,
        error <= 0.05,
        {"true_mean": truth["Y"], "fitted_mean": estimate["Y"]})


def _invertible_scm() -> InvertibleSCM:
    graph = CausalGraph(["X", "Y"], {("X", "Y")})
    return InvertibleSCM(
        graph,
        {
            "X": Unary("exp", Var("U")),
            "Y": Binary(
                "mul",
                Unary("exp", Binary("mul", Const(0.5), Var("X"))),
                Unary("exp", Var("U")),
            ),
        },
        {"X": 0.3, "Y": 0.1},
    )


def _invertible_counterfactual(seed: int) -> CausalTaskResult:
    rng = np.random.default_rng(seed)
    true = _invertible_scm()
    data = true.sample(3000, rng)
    fitted = fit_invertible_scm(
        data, true.graph, noise_kind="multiplicative")
    observed = true.sample(1, rng)
    evidence = {"X": float(observed["X"][0]), "Y": float(observed["Y"][0])}
    truth = true.counterfactual_point(evidence, {"X": 1.0})
    estimate = fitted.counterfactual_point(evidence, {"X": 1.0})
    error = abs(estimate["Y"] - truth["Y"])
    return CausalTaskResult(
        "invertible_counterfactual", "counterfactual_mean_error", error, 0.05,
        error <= 0.05,
        {"true_mean": truth["Y"], "fitted_mean": estimate["Y"],
         "evidence": evidence})


def _frontdoor_identification(seed: int) -> CausalTaskResult:
    graph = CausalGraph(
        ["U", "X", "M", "Y"],
        {("U", "X"), ("U", "Y"), ("X", "M"), ("M", "Y")})
    sets = front_door_sets(graph, "X", "Y")
    passed = {"M"} in sets
    return CausalTaskResult(
        "frontdoor_identification", "frontdoor_set_found",
        1.0 if passed else 0.0, 1.0, passed, {"sets": [sorted(s) for s in sets]})


def _iv_identification(seed: int) -> CausalTaskResult:
    graph = CausalGraph(
        ["Z", "U", "X", "Y"],
        {("Z", "X"), ("U", "X"), ("U", "Y"), ("X", "Y")})
    instruments = instrumental_variables(graph, "X", "Y")
    passed = instruments == ["Z"]
    return CausalTaskResult(
        "iv_identification", "instrument_found", 1.0 if passed else 0.0,
        1.0, passed, {"instruments": instruments})


def _frontdoor_effect(seed: int) -> CausalTaskResult:
    rng = np.random.default_rng(seed)
    n = 5000
    x = rng.normal(size=n)
    mediator = 0.8 * x + rng.normal(0.0, 0.1, n)
    effect = 1.5 * mediator + rng.normal(0.0, 0.1, n)
    estimate, se = front_door_effect_from_data(
        {"X": x, "M": mediator, "Y": effect}, "X", "M", "Y")
    error = abs(estimate - 1.2)
    return CausalTaskResult(
        "frontdoor_effect", "effect_error", error, 0.1, error <= 0.1,
        {"estimate": estimate, "std_error": se, "true_effect": 1.2})


def _iv_effect(seed: int) -> CausalTaskResult:
    rng = np.random.default_rng(seed)
    n = 5000
    instrument = rng.normal(size=n)
    confounder = rng.normal(size=n)
    x = 0.8 * instrument + 0.6 * confounder + rng.normal(0.0, 0.1, n)
    y = 1.5 * x + 0.7 * confounder + rng.normal(0.0, 0.1, n)
    estimate, se = instrumental_variable_effect(
        {"Z": instrument, "X": x, "Y": y}, "Z", "X", "Y")
    error = abs(estimate - 1.5)
    return CausalTaskResult(
        "iv_effect", "effect_error", error, 0.1, error <= 0.1,
        {"estimate": estimate, "std_error": se, "true_effect": 1.5})


def _sensitivity_bounds(seed: int) -> CausalTaskResult:
    low, high = linear_omitted_bias_bounds(1.0, 0.5, 0.4)
    passed = low == 0.8 and high == 1.2
    return CausalTaskResult(
        "sensitivity_bounds", "interval_width", high - low, 0.4, passed,
        {"low": low, "high": high})


def run_causal_bench(seed: int = 0) -> CausalBenchResult:
    return CausalBenchResult(seed, [
        _nonlinear_intervention(seed),
        _nonlinear_counterfactual(seed),
        _invertible_counterfactual(seed),
        _frontdoor_identification(seed),
        _iv_identification(seed),
        _frontdoor_effect(seed),
        _iv_effect(seed),
        _sensitivity_bounds(seed),
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.causal_bench", description="Run the Phase 3 causal benchmarks.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("causal_bench.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = run_causal_bench(args.seed)
    payload = result.to_dict()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"wrote {args.output}")
        for task in result.tasks:
            status = "PASS" if task.passed else "FAIL"
            print(f"  {status} {task.name}: {task.metric}={task.value:.4g} "
                  f"(threshold {task.threshold:g})")
        summary = result.summary()
        print(f"  summary: {summary['passed']}/{summary['total']} passed")
    return 0 if result.summary()["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
