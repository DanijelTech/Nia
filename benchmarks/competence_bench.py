"""Competence and representation-change benchmark.

Three regimes (linear, quadratic, sinusoidal) are paired with three operators
(linear, power, trigonometric).  The competence model must learn which operator
belongs to which regime.  A quadratic target with only a linear attempt must be
diagnosed as an insufficient representation, and the gap must route to
``change_representation``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from nia.metacognition import (
    CompetenceModel, Regime, RepresentationAttempt, diagnose_representation,
    route_gap,
)


def run(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.2, 3.0, 100)
    linear_data = {"x": x, "y": 2.0 * x + rng.normal(0.0, 1e-4, x.size)}
    quadratic_data = {"x": x, "y": x ** 2 + rng.normal(0.0, 1e-4, x.size)}
    sinusoidal_data = {"x": x, "y": np.sin(x) + rng.normal(0.0, 1e-4, x.size)}
    regimes = {
        "linear": Regime.from_data(linear_data, "y"),
        "quadratic": Regime.from_data(quadratic_data, "y"),
        "sinusoidal": Regime.from_data(sinusoidal_data, "y"),
    }
    model = CompetenceModel()
    for _ in range(4):
        model.record("linear", regimes["linear"], True, 0.99)
        model.record("linear", regimes["quadratic"], False, 0.2)
        model.record("linear", regimes["sinusoidal"], False, 0.1)
        model.record("power", regimes["quadratic"], True, 0.98)
        model.record("power", regimes["linear"], False, 0.3)
        model.record("power", regimes["sinusoidal"], False, 0.2)
        model.record("trig", regimes["sinusoidal"], True, 0.97)
        model.record("trig", regimes["linear"], False, 0.2)
        model.record("trig", regimes["quadratic"], False, 0.3)
    reports = {name: model.report(regime)
               for name, regime in regimes.items()}
    best = {name: report["best"]["operator"] if report["best"] else None
            for name, report in reports.items()}
    diagnosis = diagnose_representation(
        quadratic_data, "y",
        attempts=[RepresentationAttempt("linear", False, 0.2,
                                        form="linear_law")])
    change_kinds = {change.kind for change in diagnosis.changes}
    gap = route_gap({
        "kind": "representation_gap", "target": "mechanism",
        "reason": diagnosis.reason})
    passed = (
        best["linear"] == "linear"
        and best["quadratic"] == "power"
        and best["sinusoidal"] == "trig"
        and diagnosis.status == "insufficient"
        and "add_nonlinear_terms" in change_kinds
        and gap.action == "change_representation"
    )
    return {
        "task": "competence_and_representation_change",
        "seed": seed,
        "passed": passed,
        "best_operators": best,
        "regimes": {name: regime.to_dict()
                    for name, regime in regimes.items()},
        "diagnosis": diagnosis.to_dict(),
        "gap_action": gap.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.competence_bench",
        description="Run the competence and representation benchmark.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("competence_bench.json"))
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
              f"best={report['best_operators']} "
              f"diagnosis={report['diagnosis']['status']} "
              f"gap={report['gap_action']['action']}")
        print(f"wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
