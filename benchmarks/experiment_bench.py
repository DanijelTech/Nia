"""Structural experiment-design benchmark.

Two mechanisms share the output ``y`` and input ``x``:
``y = 2x`` and ``y = x^2``.  The true mechanism is quadratic.  A fixed random
sequence starts at points where both agree (x=0 and x=2), so it needs several
experiments; structural EIG should choose the disagreement region immediately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.experiment import discriminate, posterior_over_hypotheses
from nia.expression import Binary, Const, Param, Var
from nia.uncertainty import Gaussian


def _mechanisms() -> tuple[Mechanism, Mechanism]:
    linear = Mechanism(
        id="linear", name="linear", domain="experiment_bench",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("linear", ["x"], ["y"],
                  {"y": Binary("mul", Param("a"), Var("x"))},
                  {"a": Gaussian([2.0], [[4e-12]])}, form="linear_law")],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 2.0)])
    quadratic = Mechanism(
        id="quadratic", name="quadratic", domain="experiment_bench",
        entities=[Entity("x"), Entity("y")],
        laws=[Law("quadratic", ["x"], ["y"],
                  {"y": Binary("mul", Param("b"),
                               Binary("pow", Var("x"), Const(2.0)))},
                  {"b": Gaussian([1.0], [[1e-12]])}, form="power_law")],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 2.0)])
    return linear, quadratic


class _QuadraticAdapter:
    can_intervene = True
    is_external = False

    def run(self, point: dict[str, float]) -> dict[str, float]:
        return {"y": float(point["x"]) ** 2}

    def observe(self, n: int,
                rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        x = np.linspace(0.0, 2.0, n)
        return {"x": x, "y": x ** 2}


def _random_discrimination(mechanisms: list[Mechanism], adapter: Any,
                           output: str, points: list[float],
                           target: float = 0.95) -> dict[str, Any]:
    posterior = {mechanism.id: 0.5 for mechanism in mechanisms}
    experiments = 0
    for value in points:
        observed = float(adapter.run({"x": value})[output])
        posterior = posterior_over_hypotheses(
            mechanisms, [{"x": value, output: observed}], output,
            n_samples=64, rng=np.random.default_rng(0))
        experiments += 1
        if max(posterior.values()) >= target:
            break
    winner = max(posterior, key=lambda key: posterior[key])
    return {
        "winner_id": winner,
        "posterior": posterior,
        "experiments": experiments,
        "passed": winner == "quadratic" and max(posterior.values()) >= target,
    }


def run(seed: int = 0) -> dict[str, Any]:
    linear, quadratic = _mechanisms()
    adapter = _QuadraticAdapter()
    bounds = {"x": (0.0, 2.0)}
    structural = discriminate(
        [linear, quadratic], adapter, bounds, "y",
        n_candidates=128, n_samples=64, max_experiments=6,
        target_posterior=0.95, rng=np.random.default_rng(seed))
    random_sequence = [0.0, 2.0, 0.05, 1.0, 0.5, 1.5]
    random = _random_discrimination(
        [linear, quadratic], adapter, "y", random_sequence)
    structural_passed = (
        structural.winner_id == "quadratic"
        and structural.stopped_because == "posterior_reached"
    )
    passed = (
        structural_passed
        and random["passed"]
        and len(structural.experiments) <= random["experiments"]
        and len(structural.experiments) <= 2
    )
    return {
        "task": "structural_vs_random_discrimination",
        "seed": seed,
        "passed": passed,
        "true_mechanism": "quadratic",
        "structural": {
            "winner_id": structural.winner_id,
            "posterior": structural.posterior,
            "experiments": len(structural.experiments),
            "points": [experiment.point for experiment in structural.experiments],
            "stopped_because": structural.stopped_because,
        },
        "random": random,
        "experiments_saved": random["experiments"] - len(structural.experiments),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.experiment_bench",
        description="Run the structural experiment-design benchmark.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("experiment_bench.json"))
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
              f"structural={report['structural']['experiments']} experiment(s), "
              f"random={report['random']['experiments']}, "
              f"saved={report['experiments_saved']}")
        print(f"wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
