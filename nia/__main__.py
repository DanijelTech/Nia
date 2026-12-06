"""Command-line entry point: run the closed research loop and report it.

Usage:
    python -m nia --domain ideal_gas
    python -m nia --domain electrical --json
    python -m nia --domain chemical_kinetics
    python -m nia --domain darcy_flow
    python -m nia --domain pendulum
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .data import (
    DataResearchPipeline, DataResearchResult, DatasetRegistry,
    SimulationAdapter, available_datasets, load_dataset,
)
from .domains import (
    DarcyDomain, IdealGasDomain, MassActionDomain, OhmDomain, PendulumDomain,
    TabularDomain,
)
from .memory import MemoryStore
from .research import (
    AutonomousResearcher, DenyExternalActions, FileStopSwitch, ResearchJournal,
    ResearchLoop, ResearchResult, ResearchScheduler, SchedulerResult,
    SessionResult, load_network_from_memory,
)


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
    if result.cross_domain_transfer is not None:
        transfer = result.cross_domain_transfer
        lines.append(f"Cross-domain transfer: error {transfer['transfer_error']:.3g} "
                     f"(baseline {transfer['baseline_error']:.3g}, "
                     f"transferred={transfer['transferred']})")
    else:
        lines.append("Cross-domain transfer: no transferable role principle")
    lines.append(f"Metacognition: {result.metacognition['status_counts']}")
    if result.next_question is not None:
        lines.append(f"Next research question: {result.next_question['kind']} "
                     f"-> {result.next_question['target']}")
    return "\n".join(lines)


def _human_autonomy_report(result: SessionResult) -> str:
    lines = [f"Autonomous research session: {len(result.steps)} step(s)",
             f"  stopped: {result.stopped_because}",
             f"  completed: {result.completed}, blocked: {result.blocked}, "
             f"audit events: {result.audit_events}"]
    for index, step in enumerate(result.steps, 1):
        approval = "approved" if step["approved"] else "denied"
        lines.append(f"  {index}. {step['kind']} -> {step['target']}: "
                     f"{step['status']} ({approval})")
        lines.append(f"     {step['summary']}")
    return "\n".join(lines)


def _human_scheduler_report(result: SchedulerResult) -> str:
    lines = [f"Research scheduler: {len(result.steps)} step(s)",
             f"  stopped: {result.stopped_because}",
             f"  completed: {result.completed}, blocked: {result.blocked}, "
             f"needs_review: {result.needs_review}, cancelled: {result.cancelled}, "
             f"recovered: {result.recovered}",
             f"  queued remaining: {result.queued_remaining}, "
             f"audit events: {result.audit_events}"]
    for index, step in enumerate(result.steps, 1):
        approval = "approved" if step.get("approved", True) else "denied"
        lines.append(f"  {index}. {step['kind']} -> {step['target']}: "
                     f"{step['status']} ({approval})")
        lines.append(f"     {step['summary']}")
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


def _run_dataset(name: str, seed: int) -> DataResearchResult:
    dataset = load_dataset(name)
    stratify = dataset.schema.metadata.get("stratify_by")
    pipeline = DataResearchPipeline(
        dataset,
        rng=np.random.default_rng(seed),
        memory=MemoryStore(),
        registry=DatasetRegistry(),
        dataset_path=f"bundled:{name}",
        stratify_by=None if stratify is None else str(stratify),
    )
    return pipeline.run()


def _human_dataset_report(result: DataResearchResult) -> str:
    assert result.mechanism is not None
    lines = [f"NIA real-data report - dataset: {result.dataset}", ""]
    for i, step in enumerate(result.steps, 1):
        lines.append(f"  {i}. {step.name}: {step.summary}")
    lines.append("")
    lines.append(f"Discovered law: {result.mechanism.description}")
    lines.append(f"  complexity: {result.mechanism.complexity()}")
    lines.append(f"  validity conditions: {[c.description for c in result.mechanism.validity_conditions]}")
    lines.append("")
    lines.append(f"Leakage checks passed: {result.leakage['passed']} "
                 f"({result.leakage['checks']} checks)")
    lines.append(f"Holdout falsification passed: {result.falsification['passed']} "
                 f"(max relative error {result.falsification['max_relative_error']:.3g})")
    lines.append(f"Calibration ECE: {result.calibration['ece']:.4f}")
    lines.append(f"Metacognition: {result.metacognition['status_counts']}")
    lines.append("")
    lines.append("Available data-only terms:")
    for name, value in result.terms.items():
        lines.append(f"  {name:20s} {value:.4f}")
    lines.append("Unavailable without ground truth: causal, transfer, intervention, inconsistency")
    return "\n".join(lines)


def _explain_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="nia --explain",
        description="Explain a quantity from deeper principles or its law.")
    parser.add_argument("quantity")
    parser.add_argument("--memory", type=Path, default=Path("nia_memory.sqlite"))
    parser.add_argument("--at", action="append", default=[], metavar="KEY=VALUE",
                        help="input assignment (repeatable)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.memory.exists():
        print(f"memory not found: {args.memory}")
        return 1
    memory = MemoryStore(args.memory)
    network = load_network_from_memory(memory)
    producers = [mechanism for mechanism in network.active()
                 if args.quantity in mechanism.algebraic_outputs()]
    if not producers:
        print(f"no active mechanism produces {args.quantity!r}")
        return 1
    point: dict[str, float] = {}
    for assignment in args.at:
        if "=" not in assignment:
            print(f"invalid --at assignment {assignment!r}; expected KEY=VALUE")
            return 2
        key, value = assignment.split("=", 1)
        point[key.strip()] = float(value)
    payload: dict[str, Any] = {"quantity": args.quantity, "explanations": []}
    for mechanism in producers:
        inputs = dict(point)
        if not inputs:
            from .core.compression import design_points
            points = design_points(mechanism)
            inputs = points[0] if points else {}
        deeper = [candidate for candidate in network.active()
                  if candidate.id != mechanism.id]
        explanation = mechanism.explain_from_deeper_principles(deeper, inputs)
        laws = [
            {"law": law.name, "form": law.form,
             "expressions": {output: str(expression)
                             for output, expression in law.expressions.items()}}
            for law in mechanism.laws if args.quantity in law.outputs
        ]
        payload["explanations"].append({
            "mechanism_id": mechanism.id,
            "name": mechanism.name,
            "abstraction_level": mechanism.abstraction_level,
            "derived_from": list(mechanism.derived_from),
            "inputs": inputs,
            "laws": laws,
            "deeper": explanation.to_dict(),
        })
    if args.json:
        print(json.dumps(payload, indent=2, default=_json_default))
        return 0
    for entry in payload["explanations"]:
        print(f"{entry['mechanism_id']} [{entry['name']}] "
              f"level={entry['abstraction_level']} "
              f"derived_from={entry['derived_from']}")
        for law in entry["laws"]:
            for output, expression in law["expressions"].items():
                print(f"  {output} = {expression}")
        deeper = entry["deeper"]
        if deeper["agreed"]:
            print(f"  deeper explanation: {deeper['source_ids']} "
                  f"(agreement {deeper['agreement']:.3g})")
        else:
            print(f"  no agreeing deeper principle: {deeper['reason']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--continuous" in argv:
        from .run_continuous import main as continuous_main
        return continuous_main([item for item in argv if item != "--continuous"])
    if "--status" in argv:
        from .status import main as status_main
        return status_main([item for item in argv if item != "--status"])
    if "--explain" in argv:
        index = argv.index("--explain")
        return _explain_main(argv[index + 1:])
    if any(flag in argv for flag in
           ("--enter-domain", "--resume-domain", "--domain-status")):
        from .domain.cli import main as domain_main
        return domain_main(argv)
    parser = argparse.ArgumentParser(prog="nia", description="Run the NIA closed research loop.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--domain",
        choices=["ideal_gas", "electrical", "chemical_kinetics", "darcy_flow",
                 "pendulum"],
        default=None)
    source.add_argument("--dataset", choices=sorted(available_datasets()), default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="emit the full report as JSON")
    parser.add_argument("--execute-next", action="store_true",
                        help="execute the agenda's next research question")
    parser.add_argument("--autonomous-steps", type=int, default=0, metavar="N",
                        help="run N audited autonomous research steps after the loop")
    parser.add_argument("--scheduler-steps", type=int, default=0, metavar="N",
                        help="run N persistent scheduler steps with crash recovery")
    parser.add_argument("--journal", type=Path, default=None,
                        help="SQLite journal path for autonomous checkpoints and audit")
    parser.add_argument("--allow-external", action="store_true",
                        help="explicitly allow external experiment actions")
    parser.add_argument("--stop-file", type=Path, default=None,
                        help="kill switch: stop when this file exists")
    args = parser.parse_args(argv)

    if args.autonomous_steps < 0:
        parser.error("--autonomous-steps must be non-negative")
    if args.scheduler_steps < 0:
        parser.error("--scheduler-steps must be non-negative")
    if sum(bool(value) for value in (args.autonomous_steps, args.scheduler_steps,
                                     args.execute_next)) > 1:
        parser.error("--autonomous-steps, --scheduler-steps and --execute-next "
                     "are mutually exclusive")
    if (args.autonomous_steps or args.scheduler_steps) and (
            args.dataset is not None or args.domain == "pendulum"):
        parser.error(
            "autonomy is available for ideal_gas, electrical, chemical_kinetics "
            "and darcy_flow loops")
    if args.execute_next and (args.dataset is not None or args.domain == "pendulum"):
        parser.error(
            "--execute-next is available for ideal_gas, electrical, "
            "chemical_kinetics and darcy_flow loops")

    if args.dataset is not None:
        data_result = _run_dataset(args.dataset, args.seed)
        if args.json:
            print(json.dumps(data_result.to_dict(), indent=2, default=_json_default))
        else:
            print(_human_dataset_report(data_result))
        return 0

    domain_name = args.domain or "ideal_gas"
    if domain_name == "pendulum":
        report = _run_pendulum(args.seed)
        if args.json:
            print(json.dumps(report, indent=2, default=_json_default))
        else:
            print(_human_pendulum_report(report))
        return 0

    domain_factories: dict[str, Callable[[], TabularDomain]] = {
        "ideal_gas": IdealGasDomain,
        "electrical": OhmDomain,
        "chemical_kinetics": MassActionDomain,
        "darcy_flow": DarcyDomain,
    }
    domain = domain_factories[domain_name]()
    loop = ResearchLoop(domain, rng=np.random.default_rng(args.seed))
    result = loop.run()
    outcome = loop.run_next() if args.execute_next else None
    autonomy = None
    scheduler_session = None
    if args.autonomous_steps:
        journal = ResearchJournal(args.journal or ":memory:")
        try:
            session = AutonomousResearcher(
                loop.network, loop.memory, SimulationAdapter(domain), journal,
                approval=DenyExternalActions(allow_external=args.allow_external),
                consistency=loop.consistency,
                rng=np.random.default_rng(args.seed),
                max_steps=args.autonomous_steps,
                stop_requested=FileStopSwitch(args.stop_file) if args.stop_file else None,
            )
            autonomy = session.run()
        finally:
            journal.close()
    if args.scheduler_steps:
        journal = ResearchJournal(args.journal or ":memory:")
        try:
            scheduler = ResearchScheduler(
                loop.network, loop.memory, SimulationAdapter(domain), journal,
                approval=DenyExternalActions(allow_external=args.allow_external),
                consistency=loop.consistency,
                rng=np.random.default_rng(args.seed),
                max_steps=args.scheduler_steps,
                stop_requested=FileStopSwitch(args.stop_file) if args.stop_file else None,
            )
            scheduler_session = scheduler.run()
        finally:
            journal.close()
    if args.json:
        payload = result.to_dict()
        if outcome is not None:
            payload["execution_outcome"] = outcome.to_dict()
        if autonomy is not None:
            payload["autonomous_session"] = autonomy.to_dict()
        if scheduler_session is not None:
            payload["scheduler_session"] = scheduler_session.to_dict()
        print(json.dumps(payload, indent=2, default=_json_default))
    else:
        print(_human_report(result))
        if outcome is not None:
            print(f"\nExecuted next question: {outcome.question.kind} -> "
                  f"{outcome.question.target}")
            print(f"  status: {outcome.status}")
            print(f"  {outcome.summary}")
        if autonomy is not None:
            print("\n" + _human_autonomy_report(autonomy))
        if scheduler_session is not None:
            print("\n" + _human_scheduler_report(scheduler_session))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
