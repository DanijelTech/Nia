"""Evolution benchmark: discover a two-level mechanism by composition.

The world is ``z = sin(x^2) + noise``.  The seeds are two one-level mechanisms:
``u = x^2`` and ``z = sin(u)``.  Neither seed can predict ``z`` from ``x``.
The evolutionary loop must compose them and may abstract the composition to a
single law.  This is a controlled test of mechanism evolution, not a claim of
general discovery.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.evolution import (
    EvolutionArchive, EvolutionConfig, EvolutionEngine, EvolutionEvaluation,
    MechanismGenome, MechanismVariator, VariationConfig, evaluate_mechanism,
)
from nia.expression import Binary, Const, Param, Unary, Var
from nia.uncertainty import Gaussian


def _world(seed: int) -> tuple[dict[str, np.ndarray], Mechanism, Mechanism]:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.2, 3.0, 120)
    u = x ** 2
    z = np.sin(u) + rng.normal(0.0, 0.01, x.size)
    data = {"x": x, "u": u, "z": z}
    square = Mechanism(
        id="square", name="square", domain="evolution_bench",
        entities=[Entity("x"), Entity("u")],
        laws=[Law("square", ["x"], ["u"],
                  {"u": Binary("mul", Param("a"),
                               Binary("pow", Var("x"), Const(2.0)))},
                  {"a": Gaussian([1.0], [[1e-6]])}, form="power_law")],
        causal_edges=[("x", "u")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 3.0)])
    sine = Mechanism(
        id="sine", name="sine", domain="evolution_bench",
        entities=[Entity("u"), Entity("z")],
        laws=[Law("sine", ["u"], ["z"],
                  {"z": Binary("mul", Param("b"), Unary("sin", Var("u")))},
                  {"b": Gaussian([1.0], [[1e-6]])}, form="sine_law")],
        causal_edges=[("u", "z")],
        validity_conditions=[ValidityCondition.in_range("u", 0.0, 9.0)])
    return data, square, sine


def run(seed: int = 0, generations: int = 10,
        offspring: int = 4, max_evaluations: int = 100) -> dict[str, Any]:
    data, square, sine = _world(seed)
    seeds = [
        MechanismGenome.from_mechanism(square, "seed_square"),
        MechanismGenome.from_mechanism(sine, "seed_sine"),
    ]
    archive = EvolutionArchive(20)

    def evaluator(genome: MechanismGenome) -> EvolutionEvaluation:
        return evaluate_mechanism(
            genome, data, "z", input_names=["x"], archive=archive)

    variator = MechanismVariator(
        VariationConfig(), rng=np.random.default_rng(seed + 1),
        data=data, target="z")
    engine = EvolutionEngine(
        seeds, evaluator, variator,
        config=EvolutionConfig(
            population_size=8, generations=generations,
            offspring_per_generation=offspring,
            max_evaluations=max_evaluations, archive_size=20, seed=seed),
        archive=archive)
    report = engine.run()
    best = report.best
    evaluation = report.best_evaluation
    assert best is not None and evaluation is not None
    prediction = best.mechanism.predict({"x": 1.0})
    composed = bool(best.mechanism.derived_from) or len(best.mechanism.laws) > 1
    passed = (
        evaluation.passed_falsification
        and evaluation.terms.prediction < 0.1
        and composed
        and prediction.valid
        and abs(float(prediction.values["z"]) - float(np.sin(1.0))) < 0.1
    )
    return {
        "task": "two_level_composition",
        "seed": seed,
        "generations": report.generations,
        "evaluations": report.evaluations,
        "stopped_because": report.stopped_because,
        "passed": passed,
        "best_genome": best.genome_id,
        "best_total": evaluation.terms.total,
        "best_prediction": evaluation.terms.prediction,
        "best_falsification_passed": evaluation.passed_falsification,
        "best_laws": len(best.mechanism.laws),
        "best_derived_from": list(best.mechanism.derived_from),
        "archive_size": len(report.archive["entries"]),
        "lineage_records": len(report.lineage["records"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.evolution_bench",
        description="Run the mechanism evolution benchmark.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--offspring", type=int, default=4)
    parser.add_argument("--max-evaluations", type=int, default=100)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("evolution_bench.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.generations < 0:
        print("--generations must be non-negative")
        return 2
    if args.offspring < 1 or args.max_evaluations < 1:
        print("--offspring and --max-evaluations must be positive")
        return 2
    report = run(args.seed, args.generations, args.offspring,
                 args.max_evaluations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(f"{status} {report['task']}: best_total={report['best_total']:.6g} "
              f"prediction={report['best_prediction']:.6g} "
              f"laws={report['best_laws']} "
              f"derived={report['best_derived_from']}")
        print(f"wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
