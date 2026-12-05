"""Multi-level benchmark: coarse-graining, invariants, symmetry and explanation.

The micro world is ``y1 = 2*x1`` and ``y2 = 2*x2``.  Aggregating with sum gives
``Y = 2*X``.  A linear invariant ``y1 - 2*x1 = 0`` and an exchange symmetry
``x1 <-> x2`` are discovered.  A contrastive explanation attributes the macro
change to ``X``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from nia.core import (
    Entity, Law, Mechanism, ValidityCondition, coarse_grain_mechanisms,
    discover_linear_invariants, discover_symmetries, explain_contrastive,
)
from nia.expression import Binary, Param, Var
from nia.uncertainty import Gaussian


def _micro(name: str, input_name: str, output_name: str) -> Mechanism:
    return Mechanism(
        id=name, name=name, domain="multilevel_bench",
        entities=[Entity(input_name), Entity(output_name)],
        laws=[Law(name, [input_name], [output_name],
                  {output_name: Binary("mul", Param("a"), Var(input_name))},
                  {"a": Gaussian([2.0], [[1e-9]])})],
        causal_edges=[(input_name, output_name)],
        validity_conditions=[ValidityCondition.in_range(input_name, 0.0, 5.0)])


def _symmetric() -> Mechanism:
    return Mechanism(
        id="symmetric", name="symmetric", domain="multilevel_bench",
        entities=[Entity("x1"), Entity("x2"), Entity("y")],
        laws=[Law("sum", ["x1", "x2"], ["y"],
                  {"y": Binary("add", Var("x1"), Var("x2"))}, {})],
        causal_edges=[("x1", "y"), ("x2", "y")],
        validity_conditions=[ValidityCondition.in_range("x1", 0.0, 5.0),
                             ValidityCondition.in_range("x2", 0.0, 5.0)])


def run(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 5.0, 100)
    x2 = rng.uniform(0.0, 5.0, 100)
    data = {"x1": x1, "x2": x2, "y1": 2.0 * x1, "y2": 2.0 * x2}
    first = _micro("m1", "x1", "y1")
    second = _micro("m2", "x2", "y2")
    coarse = coarse_grain_mechanisms(
        [first, second], data, "Y", ["X"],
        {"X": ("x1", "x2"), "Y": ("y1", "y2")},
        aggregation="sum", mechanism_id="macro")
    macro_prediction = None
    if coarse.mechanism is not None:
        result = coarse.mechanism.predict({"X": 3.0})
        macro_prediction = float(result.values["Y"])
    invariants = discover_linear_invariants(
        {"x1": x1, "y1": data["y1"]}, tolerance=1e-6)
    symmetry = discover_symmetries(
        _symmetric(), {"x1": x1, "x2": x2}, tolerance=1e-6)
    explanation = None
    if coarse.mechanism is not None:
        explanation = explain_contrastive(
            coarse.mechanism, {"X": 1.0}, {"X": 3.0}, "Y")
    contribution = (
        explanation.contributions[0].contribution
        if explanation is not None and explanation.contributions else None)
    passed = (
        coarse.accepted
        and macro_prediction is not None
        and abs(macro_prediction - 6.0) < 0.1
        and bool(invariants)
        and any(invariant.variables == {"x1", "y1"} for invariant in invariants)
        and bool(symmetry)
        and contribution is not None
        and contribution > 0.0
    )
    return {
        "task": "coarse_grain_invariant_symmetry_explanation",
        "seed": seed,
        "passed": passed,
        "coarse": {
            "accepted": coarse.accepted,
            "expression": (str(coarse.model.expr)
                           if coarse.model is not None else None),
            "macro_prediction": macro_prediction,
            "derived_from": (coarse.mechanism.derived_from
                             if coarse.mechanism is not None else []),
        },
        "invariant": {
            "found": bool(invariants),
            "variables": sorted(invariants[0].variables) if invariants else [],
            "target": invariants[0].target if invariants else None,
        },
        "symmetry": {
            "found": bool(symmetry),
            "left": symmetry[0].left if symmetry else None,
            "right": symmetry[0].right if symmetry else None,
        },
        "explanation": {
            "kind": explanation.kind if explanation else None,
            "contribution": contribution,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.multilevel_bench",
        description="Run the multi-level mechanism benchmark.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("multilevel_bench.json"))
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
              f"macro={report['coarse']['macro_prediction']} "
              f"invariant={report['invariant']['variables']} "
              f"symmetry={report['symmetry']['left']}<->{report['symmetry']['right']}")
        print(f"wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
