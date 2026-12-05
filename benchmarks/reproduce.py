"""Reproduce the committed functional benchmark artefacts for a release.

Wall-clock timings are machine dependent; the reproducibility manifest records
them only for audit and hashes the functional content after removing timing
keys.  ``--check`` reruns the deterministic benchmark modules in temporary
files and fails when any module fails or the baseline functional contract
drifts.  It never rewrites the committed artefacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy

import nia

from .run import build_report, compare_reports

ROOT = Path(__file__).resolve().parent.parent
TIMING_KEYS = frozenset({
    "timing", "timings", "all_seconds", "median_seconds", "min_seconds",
    "p95_seconds", "duration_seconds", "elapsed_seconds", "seconds",
})
BENCHMARK_MODULES = (
    ("nia_bench", "benchmarks.nia_bench", "benchmarks/nia_bench.json"),
    ("law_bench", "benchmarks.law_bench", "benchmarks/law_bench.json"),
    ("causal_bench", "benchmarks.causal_bench", "benchmarks/causal_bench.json"),
)


def strip_timings(value: Any) -> Any:
    """Recursively remove machine-dependent timing keys."""
    if isinstance(value, dict):
        return {key: strip_timings(item) for key, item in value.items()
                if key not in TIMING_KEYS}
    if isinstance(value, list):
        return [strip_timings(item) for item in value]
    return value


def functional_digest(value: Any) -> str:
    payload = json.dumps(strip_timings(value), sort_keys=True,
                         separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def environment() -> dict[str, Any]:
    commit = "unknown"
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, timeout=10, check=False)
        if completed.returncode == 0:
            commit = completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unavailable"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "nia": nia.__version__,
        "git_commit": commit,
    }


def _run_module(module: str, output: Path, timeout: float) -> dict[str, Any]:
    command = [sys.executable, "-m", module, "--output", str(output)]
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, timeout=timeout,
        check=False)
    return {
        "module": module,
        "command": command,
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
        "output": str(output),
    }


def reproduce(seed: int = 0, repeats: int = 3,
              timeout: float = 900.0) -> dict[str, Any]:
    baseline = build_report(seed, repeats)
    reference_path = ROOT / "benchmarks" / "baseline.json"
    if not reference_path.exists():
        raise FileNotFoundError(f"missing committed baseline {reference_path}")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    baseline_problems = compare_reports(reference, baseline)

    artefacts: dict[str, Any] = {
        "baseline": {
            "module": "benchmarks.run",
            "functional_digest": functional_digest(baseline),
            "reference_digest": functional_digest(reference),
            "problems": baseline_problems,
        }
    }
    for name, module, committed in BENCHMARK_MODULES:
        output = Path(tempfile.gettempdir()) / f"nia_reproduce_{name}.json"
        run = _run_module(module, output, timeout)
        committed_path = ROOT / committed
        run["committed_digest"] = (
            functional_digest(json.loads(committed_path.read_text(encoding="utf-8")))
            if committed_path.exists() else None)
        run["functional_digest"] = (
            functional_digest(json.loads(output.read_text(encoding="utf-8")))
            if output.exists() else None)
        artefacts[name] = run

    passed = not baseline_problems and all(
        artefact.get("returncode") == 0
        for artefact in artefacts.values()
        if "returncode" in artefact)
    return {
        "schema_version": 1,
        "environment": environment(),
        "seed": seed,
        "repeats": repeats,
        "artefacts": artefacts,
        "passed": passed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.reproduce",
        description="Reproduce the functional benchmark artefacts.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--check", action="store_true",
                        help="fail when a benchmark module or baseline drifts")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("reproducibility.json"))
    args = parser.parse_args(argv)
    if args.repeats < 1:
        print("--repeats must be positive")
        return 2
    if args.timeout <= 0.0:
        print("--timeout must be positive")
        return 2

    manifest = reproduce(args.seed, args.repeats, args.timeout)
    if args.check:
        for name, artefact in manifest["artefacts"].items():
            if name == "baseline":
                problems = artefact["problems"]
                if problems:
                    print(f"baseline drift ({len(problems)} difference(s)):")
                    for problem in problems:
                        print(f"  {problem}")
                continue
            if artefact["returncode"] != 0:
                print(f"{name} failed with exit code {artefact['returncode']}")
                if artefact["stderr_tail"]:
                    print(artefact["stderr_tail"])
        if manifest["passed"]:
            print("reproducibility check passed")
        return 0 if manifest["passed"] else 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"wrote {args.output}")
    for name, artefact in manifest["artefacts"].items():
        if name == "baseline":
            print(f"  baseline: {len(artefact['problems'])} drift problem(s)")
        else:
            print(f"  {name}: exit {artefact['returncode']}")
    return 0 if manifest["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
