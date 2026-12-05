"""Grounded observation broker benchmark.

A local fake structured source provides ``y = 2x``.  The broker must rank the
allowlisted source, reduce the observation to bounded evidence, build a concept
graph with a unit, extract claims, and test the declared range claim.  No
network access is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nia.core.network import MechanismNetwork
from nia.data import ColumnSpec, DatasetSchema
from nia.data.io import CsvLayout
from nia.data.sources import RemoteSource, SourceRegistry
from nia.memory import MemoryStore
from nia.observation import (
    ObservationBroker, ObservationNeed, ObservationPipeline,
)


class _Transport:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def fetch(self, url: str, timeout_seconds: float,
              max_bytes: int) -> tuple[str, dict[str, str], bytes]:
        return url, {"content-type": "text/csv"}, self.body


def _source() -> RemoteSource:
    return RemoteSource(
        name="toy",
        url="https://data.example.org/toy.csv",
        schema=DatasetSchema(
            name="toy",
            columns=[
                ColumnSpec("x", "m", role="input", minimum=0.0, maximum=10.0),
                ColumnSpec("y", "m", role="target", minimum=0.0, maximum=20.0),
            ],
            target="y", source="benchmark", license="CC0",
            citation="synthetic toy source"),
        license="CC0",
        citation="synthetic toy source",
        layout=CsvLayout())


def _csv(rows: int = 60) -> bytes:
    lines = ["x,y"]
    for index in range(rows):
        x = index / 6.0
        lines.append(f"{x},{2.0 * x}")
    return ("\n".join(lines) + "\n").encode()


def run(rows: int = 60) -> dict[str, Any]:
    memory = MemoryStore()
    pipeline = ObservationPipeline(
        MechanismNetwork(), memory, max_rows=8, min_rows=20)
    broker = ObservationBroker(
        SourceRegistry([_source()]), pipeline,
        transport=_Transport(_csv(rows)), memory=memory)
    need = ObservationNeed(
        "benchmark", "y", ("x",), min_rows=20, units={"x": "m"})
    result = broker.observe(need)
    counts = result.claim_report.counts()
    graph_nodes = {concept.id for concept in result.concept_graph.nodes()}
    stored_graph = memory.get("concept_graph:toy")
    stored_claims = memory.get("claims:toy")
    passed = (
        not result.errors
        and len(result.matches) == 1
        and result.matches[0].target_exact
        and bool(result.reports)
        and result.reports[0].rows_observed == rows
        and result.reports[0].rows_archived <= 8
        and {"source:toy", "quantity:toy:x", "quantity:toy:y",
             "unit:m"} <= graph_nodes
        and counts.get("supported", 0) >= 1
        and counts.get("declared", 0) >= 2
        and stored_graph.kind == "concept_graph"
        and stored_claims.kind == "claim_report"
    )
    return {
        "task": "grounded_observation_broker",
        "rows": rows,
        "passed": passed,
        "matches": [match.to_dict() for match in result.matches],
        "rows_observed": result.reports[0].rows_observed if result.reports else 0,
        "rows_archived": result.reports[0].rows_archived if result.reports else 0,
        "concept_nodes": sorted(graph_nodes),
        "claim_counts": counts,
        "errors": result.errors,
        "questions": len(result.questions),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.observation_bench",
        description="Run the grounded observation broker benchmark.")
    parser.add_argument("--rows", type=int, default=60)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("observation_bench.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.rows < 20:
        print("--rows must be at least 20")
        return 2
    report = run(args.rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(f"{status} {report['task']}: "
              f"observed={report['rows_observed']} "
              f"archived={report['rows_archived']} "
              f"claims={report['claim_counts']}")
        print(f"wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
