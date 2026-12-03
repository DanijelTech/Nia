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
        journal.close()

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    print("NIA understanding snapshot")
    print(f"  mechanisms: {payload['mechanisms']} "
          f"(active {payload['active_mechanisms']}, "
          f"invalidated {payload['invalidated_mechanisms']})")
    print(f"  evidence items: {payload['evidence_items']}")
    print(f"  predictions: {payload['predictions']} "
          f"(supported {payload['supported_predictions']}, "
          f"refuted {payload['refuted_predictions']}, "
          f"untested {payload['untested_predictions']})")
    mean = payload["mean_parameter_relative_uncertainty"]
    print("  mean parameter relative uncertainty: "
          + ("n/a" if mean is None else f"{mean:.3g}"))
    print(f"  domains: {payload['domains']}")
    if "journal" in payload:
        print(f"  journal: {payload['journal']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
