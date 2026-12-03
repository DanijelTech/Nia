"""NIA-Bench: reproducible tasks across the core capabilities.

Run from the repository root:

    python -m benchmarks.nia_bench
    python -m benchmarks.nia_bench --seed 0 --output benchmarks/nia_bench.json

The suite covers prediction, causal adjustment, intervention, calibration,
transfer, exploration, mechanism compression, a real-data vertical slice, the
five reference laws and the Phase 3 causal suite.  Each task has a fixed seed,
a declared metric, a threshold and a machine-readable pass/fail result.

Every task must declare its category explicitly; there is no default.  The
categories are not cosmetic:

* ``measurement`` — measures the accuracy or quality of a numeric procedure on
  the observed sample (prediction error, calibration error, design selection,
  real-data fit).  It does not require the model to act beyond what it fitted.
* ``understanding`` — requires a mechanism to explain or act beyond the fitted
  observations: causal identification under confounding, intervention, transfer
  to a new environment or domain, compression with preserved predictions, or
  law induction.

``understanding_pass_rate`` is computed only over ``understanding`` tasks, so a
measurement task can never inflate it.  A task with an unknown or missing
category raises instead of being silently counted as understanding.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nia.causal import CausalGraph, LinearGaussianSCM
from nia.core import MechanismNetwork
from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.data import load_trees_dataset
from nia.data.pipeline import DataResearchPipeline
from nia.discovery import SymbolicModel, symbolic_regression
from nia.discovery.symbolic import classify_form
from nia.domains import IdealGasDomain, OhmDomain, TabularDomain
from nia.expression import Binary, Param, Var
from nia.exploration import GaussianHypothesis, select_experiment
from nia.metacognition import NoveltyDetector, assess, gaussian_calibration_report
from nia.models import BayesianLinearRegression
from nia.optimize import mechanism_intervention_error, normalized_rmse
from nia.uncertainty import Distribution, Gaussian
from benchmarks.causal_bench import run_causal_bench
from benchmarks.law_bench import run_law_bench


MEASUREMENT = "measurement"
UNDERSTANDING = "understanding"
CATEGORIES = frozenset({MEASUREMENT, UNDERSTANDING})


@dataclass
class TaskResult:
    name: str
    metric: str
    value: float
    threshold: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    category: str = field(kw_only=True)

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(
                f"category must be one of {sorted(CATEGORIES)}, "
                f"got {self.category!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
            "passed": self.passed,
            "category": self.category,
            "details": self.details,
        }


@dataclass
class BenchResult:
    seed: int
    tasks: list[TaskResult] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        total = len(self.tasks)
        passed = sum(1 for task in self.tasks if task.passed)
        categories: dict[str, dict[str, int]] = {}
        for task in self.tasks:
            bucket = categories.setdefault(task.category, {"total": 0, "passed": 0})
            bucket["total"] += 1
            bucket["passed"] += int(task.passed)
        understanding = [task for task in self.tasks
                         if task.category == UNDERSTANDING]
        understanding_passed = sum(1 for task in understanding if task.passed)
        return {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total else 0.0,
            "by_category": categories,
            "understanding_pass_rate": (understanding_passed / len(understanding)
                                        if understanding else 0.0),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "summary": self.summary(),
            "tasks": [task.to_dict() for task in self.tasks],
        }


def _mechanism_from_model(model: SymbolicModel, domain: TabularDomain) -> Mechanism:
    used = [name for name in domain.inputs if name in model.expr.variables()]
    params: dict[str, Distribution] = {}
    if model.param_name in model.expr.parameters():
        params[model.param_name] = model.parameter_distribution()
    law = Law(
        "nia_bench_law", used, [domain.output],
        {domain.output: model.expr}, params, form=classify_form(model.expr),
        description=str(model.expr),
    )
    validity = [ValidityCondition.in_range(name, low, high)
                for name, (low, high) in domain.bounds.items() if name in used]
    return Mechanism(
        id="nia_bench_mechanism",
        name="NIA-Bench induced mechanism",
        domain=domain.name,
        description=f"NIA-Bench induced law: {model.expr}",
        entities=[Entity(name) for name in used] + [Entity(domain.output)],
        laws=[law],
        causal_edges=[(name, domain.output) for name in used],
        validity_conditions=validity,
    )


def _prediction_task(seed: int) -> TaskResult:
    domain = IdealGasDomain()
    rng = np.random.default_rng(seed)
    train = domain.sample(400, rng)
    holdout = domain.sample(400, rng)
    model = symbolic_regression(
        {name: train[name] for name in domain.inputs}, train[domain.output],
        max_nodes=4, cap=800)
    prediction = model.predict({name: holdout[name] for name in domain.inputs})
    error = normalized_rmse(holdout[domain.output], prediction)
    return TaskResult(
        "prediction", "normalized_rmse", error, 0.05, error <= 0.05,
        {"expression": str(model.expr), "r2": model.r2,
         "n_train": 400, "n_holdout": 400},
        category=MEASUREMENT,
    )


def _causality_task(seed: int) -> TaskResult:
    graph = CausalGraph(
        ["U", "X", "Y"], {("U", "X"), ("U", "Y"), ("X", "Y")})
    scm = LinearGaussianSCM(
        graph,
        weights={("U", "X"): 0.8, ("U", "Y"): 0.7, ("X", "Y"): 1.0},
        noise_sd={"U": 0.3, "X": 0.3, "Y": 0.3},
    )
    data = scm.sample(6000, np.random.default_rng(seed))
    true_effect = scm.total_causal_effect("X", "Y")
    adjusted, se = LinearGaussianSCM.adjustment_effect_from_data(
        data, "X", "Y", {"U"})
    naive = float(np.cov(data["X"], data["Y"])[0, 1] / np.var(data["X"]))
    error = abs(adjusted - true_effect)
    return TaskResult(
        "causality", "adjusted_effect_error", error, 0.15, error <= 0.15,
        {"true_effect": true_effect, "adjusted_effect": adjusted,
         "naive_effect": naive, "std_error": se},
        category=UNDERSTANDING,
    )


def _intervention_task(seed: int) -> TaskResult:
    domain = IdealGasDomain()
    rng = np.random.default_rng(seed)
    train = domain.sample(400, rng)
    model = symbolic_regression(
        {name: train[name] for name in domain.inputs}, train[domain.output],
        max_nodes=4, cap=800)
    candidate = _mechanism_from_model(model, domain)
    truth = domain.ground_truth_mechanism()
    error = mechanism_intervention_error(
        truth, candidate, domain, {"T": 300.0}, [domain.output],
        n_samples=300, rng=np.random.default_rng(seed + 1))
    return TaskResult(
        "intervention", "intervention_mean_error", error, 0.05, error <= 0.05,
        {"intervention": {"T": 300.0}, "query": domain.output,
         "expression": str(model.expr)},
        category=UNDERSTANDING,
    )


def _calibration_task(seed: int) -> TaskResult:
    rng = np.random.default_rng(seed)
    n = 800
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = 2.0 + 3.0 * x[:, 1] + rng.normal(0.0, 0.5, size=n)
    model = BayesianLinearRegression(2, noise_var=0.25).fit(x[:600], y[:600])
    predictive = model.predict(x[600:])
    report = gaussian_calibration_report(
        y[600:], predictive.mean(), predictive.std())
    detector = NoveltyDetector(0.01).fit(x[:600])
    known = assess(model, x[600:601], detector)
    unknown = assess(model, np.array([[1.0, 50.0]]), detector)
    passed = (report.ece <= 0.05 and known.status == "known"
              and unknown.status == "unknown")
    return TaskResult(
        "calibration", "ece", report.ece, 0.05, passed,
        {"empirical_coverage": report.empirical_coverage,
         "n_calibration": report.n,
         "known_status": known.status,
         "unknown_status": unknown.status,
         "unknown_explanation": unknown.explanation},
        category=MEASUREMENT,
    )


def _transfer_task(seed: int) -> TaskResult:
    domain = IdealGasDomain()
    rng = np.random.default_rng(seed)
    train = domain.sample(400, rng)
    shifted = domain.environments(400, rng, n_envs=4)[-1]
    model = symbolic_regression(
        {name: train[name] for name in domain.inputs}, train[domain.output],
        max_nodes=4, cap=800)
    prediction = model.predict({name: shifted[name] for name in domain.inputs})
    error = normalized_rmse(shifted[domain.output], prediction)
    return TaskResult(
        "transfer", "normalized_rmse", error, 0.05, error <= 0.05,
        {"expression": str(model.expr), "n_shifted": 400},
        category=UNDERSTANDING,
    )


def _exploration_task(seed: int) -> TaskResult:
    def flat(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(x.shape[0]), np.ones(x.shape[0])

    def sloped(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return 2.0 * x[:, 0], np.ones(x.shape[0])

    hypotheses = [GaussianHypothesis("flat", flat),
                  GaussianHypothesis("sloped", sloped)]
    candidates = [np.array([[0.0]]), np.array([[0.5]]), np.array([[3.0]])]
    best, scores = select_experiment(
        candidates, hypotheses, np.array([0.5, 0.5]),
        n_samples=4000, rng=np.random.default_rng(seed))
    best_x = float(np.asarray(best)[0, 0])
    best_eig = float(scores[0][1])
    passed = best_x >= 2.5 and best_eig > 0.1
    return TaskResult(
        "exploration", "selected_design_x", best_x, 2.5, passed,
        {"best_eig": best_eig,
         "candidate_eig": [float(score) for _, score in scores]},
        category=MEASUREMENT,
    )


def _real_data_task(seed: int) -> TaskResult:
    dataset = load_trees_dataset()
    result = DataResearchPipeline(
        dataset, rng=np.random.default_rng(seed), stratify_by="Girth").run()
    prediction = float(result.terms["prediction"])
    falsification_passed = bool(result.falsification["passed"])
    passed = prediction < 0.5 and falsification_passed
    return TaskResult(
        "real_data_trees", "normalized_rmse", prediction, 0.5, passed,
        {"falsification_passed": falsification_passed,
         "ece": float(result.calibration["ece"]),
         "expression": result.mechanism.description if result.mechanism else None},
        category=MEASUREMENT,
    )


def _compression_task(seed: int) -> TaskResult:
    law = Law(
        "redundant_ohm", ["V", "R"], ["I"],
        {"I": Binary("mul", Param("a"), Binary("div", Var("V"), Var("R")))},
        {"a": Gaussian([1.0], [[0.01]])}, form="ratio_law")
    mechanism = Mechanism(
        id="compression_bench", name="redundant Ohm", domain="electrical",
        entities=[Entity("V"), Entity("R"), Entity("I")],
        laws=[law], causal_edges=[("V", "I"), ("R", "I")],
        validity_conditions=[ValidityCondition.positive("V"),
                             ValidityCondition.positive("R")],
        evidence_ids=["ev_compression"])
    result = mechanism.compressed()
    reduction = float(result.original_complexity - result.compressed_complexity)
    error = result.max_relative_error if result.max_relative_error is not None else float("inf")
    passed = bool(result.accepted and reduction >= 2.0 and error <= 1e-6)
    return TaskResult(
        "compression", "complexity_reduction", reduction, 2.0, passed,
        {"accepted": result.accepted,
         "original_complexity": result.original_complexity,
         "compressed_complexity": result.compressed_complexity,
         "removed_parameters": result.removed_parameters,
         "max_relative_error": error,
         "design_points": result.design_points,
         "expression": str(result.mechanism.laws[0].expressions["I"])
         if result.mechanism.laws else None},
        category=UNDERSTANDING,
    )


def _cross_domain_transfer_task(seed: int) -> TaskResult:
    network = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    network.add(gas)
    network.add(ohm)
    principle = network.unify(gas.id, ohm.id)
    if principle is None:
        return TaskResult(
            "cross_domain_transfer", "transfer_error", float("inf"), 0.05, False,
            {"reason": "no transferable role principle"}, category=UNDERSTANDING)
    domain = OhmDomain()
    rng = np.random.default_rng(seed)
    train = domain.sample(400, rng)
    holdout = domain.sample(400, rng)
    result = principle.transfer(train, holdout, tolerance=0.05)
    passed = bool(result.transferred and result.transfer_error <= 0.05)
    return TaskResult(
        "cross_domain_transfer", "transfer_error", result.transfer_error, 0.05,
        passed,
        {"baseline_error": result.baseline_error,
         "fitted_parameters": result.fitted_parameters,
         "source": gas.id, "target": ohm.id,
         "principle": principle.explanation},
        category=UNDERSTANDING,
    )


def _laws_task(seed: int) -> TaskResult:
    result = run_law_bench(seed)
    failed = [task.name for task in result.tasks if not task.passed]
    passed = not failed
    return TaskResult(
        "laws", "failed_law_tasks", float(len(failed)), 0.0, passed,
        {"summary": result.summary(), "failed": failed,
         "tasks": [task.to_dict() for task in result.tasks]},
        category=UNDERSTANDING,
    )


def _causal_phase3_task(seed: int) -> TaskResult:
    result = run_causal_bench(seed)
    failed = [task.name for task in result.tasks if not task.passed]
    passed = not failed
    return TaskResult(
        "causal_phase3", "failed_causal_tasks", float(len(failed)), 0.0, passed,
        {"summary": result.summary(), "failed": failed,
         "tasks": [task.to_dict() for task in result.tasks]},
        category=UNDERSTANDING,
    )


def run_benchmark(seed: int = 0) -> BenchResult:
    tasks = [
        _prediction_task(seed),
        _causality_task(seed),
        _intervention_task(seed),
        _calibration_task(seed),
        _transfer_task(seed),
        _exploration_task(seed),
        _compression_task(seed),
        _cross_domain_transfer_task(seed),
        _real_data_task(seed),
        _laws_task(seed),
        _causal_phase3_task(seed),
    ]
    return BenchResult(seed=seed, tasks=tasks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.nia_bench", description="Run the NIA-Bench suite.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("nia_bench.json"))
    parser.add_argument("--json", action="store_true",
                        help="print the full report as JSON")
    args = parser.parse_args(argv)

    result = run_benchmark(args.seed)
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
