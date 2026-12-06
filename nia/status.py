"""Print a read-only understanding snapshot for a NIA memory/journal."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .memory import MemoryStore
from .metacognition.growth import understanding_snapshot
from .research import ResearchJournal, load_network_from_memory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nia.status",
        description="Show mechanisms, evidence, predictions and uncertainty.")
    parser.add_argument("--memory", type=Path,
                        default=Path("nia_memory.sqlite"))
    parser.add_argument("--journal", type=Path,
                        default=Path("nia_journal.sqlite"))
    parser.add_argument("--events", type=int, default=50,
                        help="number of recent journal events to show")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if not args.memory.exists():
        print(f"memory not found: {args.memory}")
        return 1
    memory = MemoryStore(args.memory)
    network = load_network_from_memory(memory)
    payload: dict[str, Any] = understanding_snapshot(
        network, memory).to_dict()
    if args.journal.exists():
        journal = ResearchJournal(args.journal)
        stats = journal.stats()
        payload["journal"] = {
            "events": stats["events"],
            "completed_tasks": stats["completed_tasks"],
            "queue": journal.queue_stats(),
        }
        payload["recent_events"] = [
            event.to_dict() for event in journal.recent_events(args.events)]
        journal.close()

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    print("NIA understanding snapshot")
    print(f"  mechanisms: {payload['mechanisms']} "
          f"(active {payload['active_mechanisms']}, "
          f"invalidated {payload['invalidated_mechanisms']})")
    print(f"  understanding: {payload['mechanisms_understood']} understood, "
          f"{payload['mechanisms_not_understood']} not understood, "
          f"{payload['mechanisms_refuted']} refuted")
    print(f"  evidence items: {payload['evidence_items']}")
    print(f"  predictions: {payload['predictions']} "
          f"(supported {payload['supported_predictions']}, "
          f"refuted {payload['refuted_predictions']}, "
          f"untested {payload['untested_predictions']}, "
          f"inconclusive {payload['inconclusive_predictions']})")
    mean = payload["mean_parameter_relative_uncertainty"]
    print("  mean parameter relative uncertainty: "
          + ("n/a" if mean is None else f"{mean:.3g}"))
    print(f"  domains: {payload['domains']}")
    if "journal" in payload:
        print(f"  journal: {payload['journal']}")
    print()
    print("mechanisms:")
    for detail in payload["mechanism_details"]:
        understanding = detail.get("understanding", {})
        print(f"  - {detail['id']} [{detail['status']}] "
              f"domain={detail['domain']} "
              f"understanding={understanding.get('status', '?')}"
              + (f" missing={understanding.get('missing')}"
                 if understanding.get("missing") else ""))
        for law in detail["laws"]:
            for output, expression in law["expressions"].items():
                print(f"      {output} = {expression}")
            if law["parameters"]:
                rendered = ", ".join(
                    f"{name}={value['mean']:.6g}±{value['std']:.3g}"
                    for name, value in law["parameters"].items())
                print(f"      parameters: {rendered}")
        if detail["validity_conditions"]:
            print(f"      validity: {detail['validity_conditions']}")
        print(f"      evidence: {len(detail['evidence_ids'])} item(s)")
        if detail["predictions"]:
            predictions = ", ".join(
                f"{prediction['status']}:{prediction['statement']}"
                for prediction in detail["predictions"])
            print(f"      predictions: {predictions}")
        if detail["limitations"]:
            print(f"      limitations: {detail['limitations']}")
    recent = payload.get("recent_events", [])
    if recent:
        print()
        print("recent events:")
        for event in recent:
            target = event["target"] or ""
            print(f"  {event['timestamp']} {event['kind']} "
                  f"{event['status']} {target} | {event['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
