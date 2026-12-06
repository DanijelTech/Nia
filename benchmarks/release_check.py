"""Release gates for NIA 1.0.

The gates are explicit and machine-checkable: version consistency, absence of
placeholders, required release documents, the deterministic benchmark contract,
the NIA-Bench/law/causal suites, reproducibility, and (with ``--full``) tests,
lint and strict typing.  A release report is written for the tag audit trail.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nia

ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER = re.compile(r"\b(TODO|FIXME|XXX|NotImplementedError)\b")
REQUIRED_DOCUMENTS = (
    "README.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "GOVERNANCE.md",
    "CITATION.cff",
    "docs/REPRODUCIBILITY.md",
    "docs/RELEASE_CHECKLIST.md",
    "docs/RELEASE_NOTES_v1.0.md",
    "docs/adr/ADR-0007-license-and-governance.md",
    "docs/adr/ADR-0008-release-gates.md",
)


def version_gate() -> dict[str, Any]:
    try:
        pyproject = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        declared = str(pyproject["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        return {"name": "version", "passed": False,
                "detail": f"cannot read pyproject version: {exc}"}
    passed = declared == nia.__version__
    return {
        "name": "version",
        "passed": passed,
        "detail": f"pyproject={declared} package={nia.__version__}",
    }


def placeholder_gate() -> dict[str, Any]:
    hits: list[str] = []
    for path in sorted((ROOT / "nia").rglob("*.py")):
        for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            if PLACEHOLDER.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{line_number}: {line.strip()}")
    return {
        "name": "no_placeholders",
        "passed": not hits,
        "detail": "clean" if not hits else "; ".join(hits[:10]),
    }


def documents_gate() -> dict[str, Any]:
    missing = [name for name in REQUIRED_DOCUMENTS
               if not (ROOT / name).exists()]
    return {
        "name": "release_documents",
        "passed": not missing,
        "detail": "present" if not missing else f"missing: {missing}",
    }


def _run_gate(name: str, command: list[str],
              timeout: float = 1200.0) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True,
            timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "passed": False,
            "command": command,
            "duration_seconds": time.perf_counter() - started,
            "detail": f"timed out after {exc.timeout:.0f}s",
        }
    return {
        "name": name,
        "passed": completed.returncode == 0,
        "command": command,
        "returncode": completed.returncode,
        "duration_seconds": time.perf_counter() - started,
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
    }


def release_report(full: bool = False,
                   static_only: bool = False) -> dict[str, Any]:
    if full and static_only:
        raise ValueError("full and static_only are mutually exclusive")
    gates = [version_gate(), placeholder_gate(), documents_gate()]
    if not static_only:
        gates.extend([
            _run_gate("baseline", [
                sys.executable, "-m", "benchmarks.run",
                "--check", "--check-performance"]),
            _run_gate("nia_bench", [
                sys.executable, "-m", "benchmarks.nia_bench",
                "--output", "/tmp/nia_release_nia_bench.json"]),
            _run_gate("law_bench", [
                sys.executable, "-m", "benchmarks.law_bench",
                "--output", "/tmp/nia_release_law_bench.json"]),
            _run_gate("causal_bench", [
                sys.executable, "-m", "benchmarks.causal_bench",
                "--output", "/tmp/nia_release_causal_bench.json"]),
            _run_gate("external_bench", [
                sys.executable, "-m", "benchmarks.external_bench", "--check",
                "--output", "/tmp/nia_release_external_bench.json"]),
            _run_gate("reproducibility", [
                sys.executable, "-m", "benchmarks.reproduce", "--check"]),
        ])
    if full:
        gates.extend([
            _run_gate("pytest", [sys.executable, "-m", "pytest", "-q"]),
            _run_gate("pyflakes", [
                sys.executable, "-m", "pyflakes", "nia", "tests", "benchmarks"]),
            _run_gate("mypy", [
                sys.executable, "-m", "mypy", "nia", "benchmarks"]),
        ])
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": nia.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "full": full,
        "static_only": static_only,
        "gates": gates,
        "passed": all(gate["passed"] for gate in gates),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.release_check",
        description="Run the NIA release gates.")
    parser.add_argument("--full", action="store_true",
                        help="also run pytest, pyflakes and mypy")
    parser.add_argument("--static-only", action="store_true",
                        help="only version, placeholder and document gates")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    output = args.output
    if output is None:
        output = Path(__file__).with_name(
            "release_static_report.json" if args.static_only
            else "release_report.json")
    report = release_report(args.full, args.static_only)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    for gate in report["gates"]:
        status = "PASS" if gate["passed"] else "FAIL"
        detail = gate.get("detail", "")
        print(f"{status} {gate['name']}: {detail}")
    print(f"release gates {'passed' if report['passed'] else 'failed'}")
    print(f"wrote {output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
