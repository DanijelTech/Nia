"""Command-line entry point: run the closed research loop and report it.

Usage:
    python -m nia --domain ideal_gas
    python -m nia --domain electrical --json
    python -m nia --domain pendulum
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from .domains import IdealGasDomain, OhmDomain, PendulumDomain
from .research import ResearchLoop, ResearchResult


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _human_report(result: ResearchResult) -> str:
    assert result.discovered_mechanism is not None
    assert result.objective is not None
    assert result.falsification is not None
    assert result.shared_structure is not None
    assert result.metacognition is not None
    lines = [f"NIA research report - domain: {result.domain}", ""]
    lines.append("Research steps:")
    for i, step in enumerate(result.steps, 1):
        lines.append(f"  {i}. {step.name}: {step.summary}")
    lines.append("")
    mech = result.discovered_mechanism
    lines.append(f"Discovered mechanism: {mech.description}")
    lines.append(f"  complexity: {mech.complexity()}")
    lines.append(f"  causal edges: {mech.causal_edges}")
    lines.append("")
    lines.append("Competing hypotheses (posterior):")
    for hyp, post in zip(result.hypotheses, result.posterior):
        lines.append(f"  {hyp['expression']}  p={post:.3f}  r2={hyp['r2']:.4f}")
    lines.append("")
    obj = result.objective
    lines.append(f"NIA* objective: {obj.total:.4f}")
    for name, value in obj.terms.as_dict().items():
        lines.append(f"  {name:14s} {value:.4f}")
    lines.append("")
    lines.append(f"Falsification passed: {result.falsification['passed']} "
                 f"(max relative error {result.falsification['max_relative_error']:.3g})")
    lines.append(f"Cross-domain structure: {result.shared_structure['forms']} "
                 f"(score {result.shared_structure['score']:.2f})")
    lines.append(f"Metacognition: {result.metacognition['status_counts']}")
    return "\n".join(lines)


def _run_pendulum(seed: int) -> dict[str, Any]:
    domain = PendulumDomain()
    rng = np.random.default_rng(seed)
    times, observed, _ = domain.sample_trajectory(rng=rng)
    fit = domain.fit_from_trajectory(times, observed)
    assert fit.param_covariance is not None
    std = {p: float(np.sqrt(fit.param_covariance[i, i]))
           for i, p in enumerate(fit.param_names)}
    return {
        "domain": domain.name,
        "n_times": int(times.size),
        "true_params": dict(domain.truth_params),
        "fitted_params": {k: float(v) for k, v in fit.params.items()},
        "param_std": std,
    }


def _human_pendulum_report(report: dict[str, Any]) -> str:
    lines = [f"NIA pendulum fit - {report['n_times']} samples", ""]
    lines.append("Parameters (truth -> fit +/- std):")
    for name in report["true_params"]:
        lines.append(
            f"  {name:10s} {report['true_params'][name]:.4g} -> "
            f"{report['fitted_params'][name]:.4g} +/- {report['param_std'][name]:.3g}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nia", description="Run the NIA closed research loop.")
    parser.add_argument("--domain", choices=["ideal_gas", "electrical", "pendulum"],
                        default="ideal_gas")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="emit the full report as JSON")
    args = parser.parse_args(argv)

    if args.domain == "pendulum":
        report = _run_pendulum(args.seed)
        if args.json:
            print(json.dumps(report, indent=2, default=_json_default))
        else:
            print(_human_pendulum_report(report))
        return 0

    domain = IdealGasDomain() if args.domain == "ideal_gas" else OhmDomain()
    result = ResearchLoop(domain, rng=np.random.default_rng(args.seed)).run()
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=_json_default))
    else:
        print(_human_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
