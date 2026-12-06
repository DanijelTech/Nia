"""Benchmark laws for Phase 2: multi-parameter induction and SINDy.

Run from the repository root:

    python -m benchmarks.law_bench
    python -m benchmarks.law_bench --seed 0 --output benchmarks/law_bench.json

The five tasks cover ideal gas, Ohm, Kepler, exponential decay and the
pendulum.  Algebraic laws are checked with the dimensional-analysis module;
the pendulum is discovered as a sparse ODE with SINDy.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nia.discovery.parametric import select_parametric
from nia.discovery.sindy import SINDyModel, sindy_from_segments
from nia.discovery.units import (
    DIMENSIONLESS, JOULE, KELVIN, METRE, OHM, PASCAL, SECOND, VOLT, AMPERE,
    assert_unit,
)
from nia.domains import PendulumDomain
from nia.expression import Binary, Const, Expr, Param, Unary, Var


@dataclass
class LawTaskResult:
    name: str
    metric: str
    value: float
    threshold: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metric": self.metric,
            "value": self.value,
            "threshold": self.threshold,
            "passed": self.passed,
            "details": self.details,
        }


@dataclass
class LawBenchResult:
    seed: int
    tasks: list[LawTaskResult] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        total = len(self.tasks)
        passed = sum(1 for task in self.tasks if task.passed)
        return {"total": total, "passed": passed, "failed": total - passed,
                "pass_rate": passed / total if total else 0.0}

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "summary": self.summary(),
                "tasks": [task.to_dict() for task in self.tasks]}


def _ideal_gas(seed: int) -> LawTaskResult:
    rng = np.random.default_rng(seed)
    temperature = rng.uniform(200.0, 400.0, 300)
    volume = rng.uniform(0.01, 0.05, 300)
    pressure = 8.314 * temperature / volume
    model = select_parametric({"T": temperature, "V": volume}, pressure)
    unit_ok = True
    try:
        law = model.to_law("ideal_gas", ["T", "V"], "P")
        from nia.discovery.units import law_unit_consistent
        unit_ok = law_unit_consistent(
            law, {"T": KELVIN, "V": METRE ** 3}, {"p0": JOULE / KELVIN},
            {"P": PASCAL})
    except Exception:
        unit_ok = False
    passed = (model.r2 >= 0.999 and abs(model.params["p0"] - 8.314) <= 0.084
              and unit_ok)
    return LawTaskResult(
        "ideal_gas", "r2", model.r2, 0.999, passed,
        {"expression": str(model.expr), "p0": model.params["p0"],
         "unit_consistent": unit_ok})


def _ohm(seed: int) -> LawTaskResult:
    rng = np.random.default_rng(seed)
    voltage = rng.uniform(1.0, 10.0, 300)
    resistance = rng.uniform(1.0, 100.0, 300)
    current = voltage / resistance
    model = select_parametric({"V": voltage, "R": resistance}, current)
    unit_ok = True
    try:
        law = model.to_law("ohm", ["V", "R"], "I")
        from nia.discovery.units import law_unit_consistent
        unit_ok = law_unit_consistent(
            law, {"V": VOLT, "R": OHM}, {"p0": DIMENSIONLESS},
            {"I": AMPERE})
    except Exception:
        unit_ok = False
    passed = (model.r2 >= 0.999 and abs(model.params["p0"] - 1.0) <= 0.01
              and unit_ok)
    return LawTaskResult(
        "ohm", "r2", model.r2, 0.999, passed,
        {"expression": str(model.expr), "p0": model.params["p0"],
         "unit_consistent": unit_ok})


def _kepler(seed: int) -> LawTaskResult:
    rng = np.random.default_rng(seed)
    semi_major = rng.uniform(1.0e10, 5.0e11, 300)
    mu = 1.32712440018e20
    period_squared = semi_major ** 3 / mu
    model = select_parametric({"a": semi_major}, period_squared)
    exponent = float(model.params["p1"])
    expected_p0 = 1.0 / mu
    unit_ok = True
    try:
        reference = Binary(
            "mul", Param("p0"),
            Binary("pow", Var("a"), Const(round(exponent, 9))))
        assert_unit(reference,
                    {"p0": SECOND ** 2 / (METRE ** 3), "a": METRE},
                    SECOND ** 2)
    except Exception:
        unit_ok = False
    passed = (model.r2 >= 0.999 and abs(exponent - 3.0) <= 0.03
              and abs(model.params["p0"] - expected_p0) / expected_p0 <= 0.02
              and unit_ok)
    return LawTaskResult(
        "kepler", "exponent", exponent, 3.0, passed,
        {"expression": str(model.expr), "p0": model.params["p0"],
         "r2": model.r2, "unit_consistent": unit_ok})


def _exponential_decay(seed: int) -> LawTaskResult:
    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, 5.0, 300)
    target = 3.0 * np.exp(-0.7 * times) + rng.normal(0.0, 1e-6, times.size)
    model = select_parametric({"t": times}, target)
    rate = abs(float(model.params["p1"]))
    unit_ok = True
    try:
        exponent: Expr = Binary("mul", Param("p1"), Var("t"))
        exponent = Unary("neg", exponent)
        reference = Binary("mul", Param("p0"), Unary("exp", exponent))
        assert_unit(reference,
                    {"p0": DIMENSIONLESS, "p1": SECOND ** -1, "t": SECOND},
                    DIMENSIONLESS)
    except Exception:
        unit_ok = False
    passed = (model.r2 >= 0.999 and abs(model.params["p0"] - 3.0) <= 0.03
              and abs(rate - 0.7) <= 0.02 and unit_ok)
    return LawTaskResult(
        "exponential_decay", "rate", rate, 0.7, passed,
        {"expression": str(model.expr), "p0": model.params["p0"],
         "r2": model.r2, "unit_consistent": unit_ok})


def _pendulum(seed: int) -> LawTaskResult:
    domain = PendulumDomain()
    segments: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    for index, theta0 in enumerate((0.4, 0.8, 1.2, 1.6)):
        times, observed, _ = domain.sample_trajectory(
            120, 5.0, theta0=theta0, noise_sd=0.002,
            rng=np.random.default_rng(seed + index))
        segments.append((times, observed))
    model: SINDyModel = sindy_from_segments(
        segments, ["theta", "omega"], degree=2, include_sin=True,
        threshold=0.1, derivative_method="local_polynomial")
    theta_omega = model.coefficient("theta", "omega")
    omega_sin = model.coefficient("omega", "sin(theta)")
    omega_damping = model.coefficient("omega", "omega")
    min_r2 = min(model.r2.values())
    passed = (min_r2 >= 0.99 and abs(theta_omega - 1.0) <= 0.05
              and abs(omega_sin + 9.81) <= 0.5
              and abs(omega_damping + 0.2) <= 0.05)
    return LawTaskResult(
        "pendulum", "min_r2", min_r2, 0.99, passed,
        {"theta_omega": theta_omega, "omega_sin": omega_sin,
         "omega_damping": omega_damping, "r2": model.r2,
         "coefficients": model.to_dict()["coefficients"]})


def run_law_bench(seed: int = 0) -> LawBenchResult:
    return LawBenchResult(seed, [
        _ideal_gas(seed),
        _ohm(seed),
        _kepler(seed),
        _exponential_decay(seed),
        _pendulum(seed),
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.law_bench", description="Run the NIA law benchmarks.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("law_bench.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = run_law_bench(args.seed)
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
