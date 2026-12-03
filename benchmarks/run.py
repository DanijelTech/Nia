"""Deterministic baseline benchmark harness for NIA.

Run from the repository root:

    python -m benchmarks.run
    python -m benchmarks.run --output benchmarks/baseline.json --repeats 3

Functional metrics are deterministic for a fixed seed.  Wall-clock timings are
machine dependent; the JSON records all samples so regressions can be compared
on the same machine.

``benchmarks/budgets.json`` turns the plan's latency trigger into a number:
each workload has an explicit p95 ceiling.  ``--check-performance`` fails when a
measured p95 exceeds its ceiling, which is the condition that activates the
ADR-0005 review for compiled kernels.  The ceiling is a regression guard, not a
latency SLO: it is set to ``max(1 s, 3 x reference p95)`` so ordinary machine
variance does not trip it while an order-of-magnitude regression does.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from nia.data import load_airfoil_dataset, load_trees_dataset
from nia.data.pipeline import DataResearchPipeline
from nia.discovery import symbolic_regression
from nia.domains import IdealGasDomain, OhmDomain, PendulumDomain
from nia.memory import MemoryStore
from nia.research import ResearchLoop

T = TypeVar("T")


def _timed(fn: Callable[[], T], repeats: int) -> tuple[T, list[float]]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    result: T | None = None
    durations: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        durations.append(time.perf_counter() - start)
    assert result is not None
    return result, durations


def _percentile(durations: list[float], q: float) -> float:
    """Nearest-rank percentile; for a small sample p95 is the worst sample."""
    if not durations:
        raise ValueError("durations must be non-empty")
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    ordered = sorted(durations)
    rank = math.ceil(q * len(ordered)) - 1
    return ordered[min(max(rank, 0), len(ordered) - 1)]


def _timing(durations: list[float]) -> dict[str, Any]:
    return {
        "median_seconds": statistics.median(durations),
        "min_seconds": min(durations),
        "p95_seconds": _percentile(durations, 0.95),
        "all_seconds": durations,
    }


def _research_metrics(domain_name: str, seed: int, repeats: int) -> dict[str, Any]:
    domain = IdealGasDomain() if domain_name == "ideal_gas" else OhmDomain()

    def run() -> dict[str, Any]:
        loop = ResearchLoop(domain, rng=np.random.default_rng(seed))
        result = loop.run()
        assert result.objective is not None
        assert result.falsification is not None
        return {
            "nia_star": result.objective.total,
            "prediction": result.objective.terms.prediction,
            "causal": result.objective.terms.causal,
            "transfer": result.objective.terms.transfer,
            "intervention": result.objective.terms.intervention,
            "falsification_passed": result.falsification["passed"],
            "shared_score": result.shared_structure["score"]
            if result.shared_structure is not None else None,
        }

    metrics, durations = _timed(run, repeats)
    return {"metrics": metrics, "timing": _timing(durations)}


def _symbolic_metrics(seed: int, repeats: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    temperature = rng.uniform(200.0, 400.0, 500)
    volume = rng.uniform(0.01, 0.05, 500)
    pressure = 8.314 * temperature / volume
    variables = {"T": temperature, "V": volume}

    def run() -> dict[str, Any]:
        model = symbolic_regression(variables, pressure, max_nodes=4)
        return {
            "expression": str(model.expr),
            "param_value": model.param_value,
            "r2": model.r2,
            "bic": model.bic,
        }

    metrics, durations = _timed(run, repeats)
    return {"metrics": metrics, "timing": _timing(durations)}


def _memory_metrics(seed: int, repeats: int, n_items: int = 1000) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    store = MemoryStore()
    words = ["thermodynamics", "electromagnetism", "pressure", "current",
             "temperature", "voltage", "ratio", "mechanism"]
    for i in range(n_items):
        text = " ".join(rng.choice(words, size=5).tolist())
        store.put(f"item-{i}", 3, "mechanism", f"mechanism {i}",
                  {"text": text}, salience=float(rng.uniform(0.1, 2.0)))

    def run() -> int:
        return len(store.search("thermodynamics pressure ratio", limit=10, touch=False))

    hits, durations = _timed(run, repeats)
    return {
        "metrics": {"n_items": n_items, "hits": hits},
        "timing": _timing(durations),
    }


def _data_pipeline_metrics(dataset_name: str, seed: int,
                            repeats: int) -> dict[str, Any]:
    dataset = (load_trees_dataset() if dataset_name == "trees"
               else load_airfoil_dataset())
    stratify = dataset.schema.metadata.get("stratify_by")
    stratify_by = None if stratify is None else str(stratify)

    def run() -> dict[str, Any]:
        result = DataResearchPipeline(
            dataset, rng=np.random.default_rng(seed),
            stratify_by=stratify_by).run()
        return {
            "prediction": result.terms["prediction"],
            "uncertainty": result.terms["uncertainty"],
            "falsification_passed": result.falsification["passed"],
            "max_normalized_error": result.falsification["max_relative_error"],
        }

    metrics, durations = _timed(run, repeats)
    return {"metrics": metrics, "timing": _timing(durations)}


def _pendulum_metrics(seed: int, repeats: int) -> dict[str, Any]:
    domain = PendulumDomain()
    times, observed, _ = domain.sample_trajectory(
        n_times=120, t_max=6.0, noise_sd=0.01, rng=np.random.default_rng(seed))

    def run() -> dict[str, float]:
        fit = domain.fit_from_trajectory(times, observed)
        return {name: float(value) for name, value in fit.params.items()}

    metrics, durations = _timed(run, repeats)
    return {"metrics": metrics, "timing": _timing(durations)}


def build_report(seed: int, repeats: int) -> dict[str, Any]:
    return {
        "seed": seed,
        "repeats": repeats,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "benchmarks": {
            "research_ideal_gas": _research_metrics("ideal_gas", seed, repeats),
            "research_electrical": _research_metrics("electrical", seed, repeats),
            "symbolic_regression": _symbolic_metrics(seed, repeats),
            "memory_search": _memory_metrics(seed, repeats),
            "pendulum_fit": _pendulum_metrics(seed, repeats),
            "data_trees": _data_pipeline_metrics("trees", seed, repeats),
            "data_airfoil": _data_pipeline_metrics("airfoil", seed, repeats),
        },
    }


def compare_reports(reference: dict[str, Any], current: dict[str, Any],
                    rtol: float = 1e-4, atol: float = 1e-9) -> list[str]:
    """Return functional differences between a baseline and a fresh report.

    Timing samples are deliberately ignored: they are machine dependent.
    Everything else is a deterministic contract for a fixed seed.
    """
    problems: list[str] = []

    def walk(expected: Any, actual: Any, path: str) -> None:
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                problems.append(f"{path}: expected an object, got {type(actual).__name__}")
                return
            for key in expected:
                if key == "timing":
                    continue
                if key not in actual:
                    problems.append(f"{path}.{key}: missing from current report")
                else:
                    walk(expected[key], actual[key], f"{path}.{key}")
            for key in actual:
                if key not in expected and key != "timing":
                    problems.append(f"{path}.{key}: unexpected in current report")
            return
        if isinstance(expected, list):
            if not isinstance(actual, list) or len(expected) != len(actual):
                problems.append(f"{path}: list shape differs")
                return
            for index, (left, right) in enumerate(zip(expected, actual)):
                walk(left, right, f"{path}[{index}]")
            return
        if isinstance(expected, bool) or isinstance(actual, bool):
            if expected != actual:
                problems.append(f"{path}: {expected!r} != {actual!r}")
            return
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            if not math.isclose(float(expected), float(actual), rel_tol=rtol, abs_tol=atol):
                problems.append(f"{path}: {expected!r} != {actual!r}")
            return
        if expected != actual:
            problems.append(f"{path}: {expected!r} != {actual!r}")

    walk(reference.get("benchmarks", {}), current.get("benchmarks", {}), "benchmarks")
    return problems


def compare_performance(report: dict[str, Any], budgets: dict[str, Any],
                        factor: float = 1.0) -> list[str]:
    """Return every p95 ceiling violation between a report and its budgets.

    The budget document must cover every workload in the report and must not
    name a workload the report does not contain.  A missing ceiling is a
    contract violation, not a free pass.
    """
    if factor <= 0.0:
        raise ValueError("factor must be positive")
    workloads = budgets.get("workloads")
    if not isinstance(workloads, dict) or not workloads:
        raise ValueError("budget document must contain a non-empty 'workloads' object")
    problems: list[str] = []
    benchmarks = report.get("benchmarks", {})
    if not isinstance(benchmarks, dict):
        raise ValueError("report must contain a 'benchmarks' object")
    for name in benchmarks:
        if name not in workloads:
            problems.append(f"{name}: no performance budget")
    for name, ceiling in workloads.items():
        if name not in benchmarks:
            problems.append(f"{name}: budget without a benchmark")
            continue
        if not isinstance(ceiling, (int, float)) or ceiling <= 0:
            problems.append(f"{name}: invalid budget {ceiling!r}")
            continue
        timing = benchmarks[name].get("timing", {})
        p95 = timing.get("p95_seconds") if isinstance(timing, dict) else None
        if not isinstance(p95, (int, float)):
            problems.append(f"{name}: report has no p95_seconds")
            continue
        if p95 > ceiling * factor:
            problems.append(
                f"{name}: p95 {p95:.3f}s exceeds budget {ceiling:.3f}s")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks.run",
                                     description="Run the NIA baseline benchmarks.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("baseline.json"))
    parser.add_argument("--check", action="store_true",
                        help="compare functional metrics with the committed baseline")
    parser.add_argument("--check-performance", action="store_true",
                        help="fail when a measured p95 exceeds its committed budget")
    parser.add_argument("--baseline", type=Path,
                        default=Path(__file__).with_name("baseline.json"),
                        help="reference report used by --check")
    parser.add_argument("--budget", type=Path,
                        default=Path(__file__).with_name("budgets.json"),
                        help="p95 budget document used by --check-performance")
    args = parser.parse_args(argv)

    report = build_report(args.seed, args.repeats)
    failed = False
    if args.check:
        if not args.baseline.exists():
            print(f"missing baseline report {args.baseline}")
            return 1
        reference = json.loads(args.baseline.read_text(encoding="utf-8"))
        problems = compare_reports(reference, report)
        if problems:
            failed = True
            print(f"baseline check failed ({len(problems)} difference(s)):")
            for problem in problems:
                print(f"  {problem}")
        else:
            print(f"baseline check passed against {args.baseline}")
    if args.check_performance:
        if not args.budget.exists():
            print(f"missing performance budget {args.budget}")
            return 1
        budgets = json.loads(args.budget.read_text(encoding="utf-8"))
        problems = compare_performance(report, budgets)
        if problems:
            failed = True
            print(f"performance check failed ({len(problems)} violation(s)):")
            for problem in problems:
                print(f"  {problem}")
        else:
            print(f"performance check passed against {args.budget}")
    if args.check or args.check_performance:
        return 1 if failed else 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"wrote {args.output}")
    for name, payload in report["benchmarks"].items():
        print(f"  {name}: {payload['timing']['median_seconds']:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
