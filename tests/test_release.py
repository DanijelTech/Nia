import json
import sys

import nia
from benchmarks import release_check, reproduce


def test_version_gate_matches_package_and_pyproject():
    gate = release_check.version_gate()
    assert gate["passed"], gate["detail"]
    assert nia.__version__ == "1.0.0"


def test_placeholder_gate_is_clean():
    gate = release_check.placeholder_gate()
    assert gate["passed"], gate["detail"]


def test_release_documents_exist():
    gate = release_check.documents_gate()
    assert gate["passed"], gate["detail"]


def test_static_release_report_passes_and_names_gates():
    report = release_check.release_report(static_only=True)
    assert report["passed"]
    names = {gate["name"] for gate in report["gates"]}
    assert {"version", "no_placeholders", "release_documents"} <= names
    assert report["version"] == "1.0.0"


def test_release_check_cli_writes_a_report(tmp_path):
    output = tmp_path / "release_report.json"
    assert release_check.main(["--static-only", "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["passed"]
    assert payload["static_only"]


def test_reproducibility_digest_ignores_timings_but_not_functional_data():
    first = {
        "benchmarks": {
            "a": {"metrics": {"prediction": 0.1}, "timing": {"p95_seconds": 1.0}},
        },
        "environment": {"python": "3.11"},
    }
    second = {
        "benchmarks": {
            "a": {"metrics": {"prediction": 0.1},
                  "timing": {"p95_seconds": 999.0}},
        },
        "environment": {"python": "3.11"},
    }
    different = {
        "benchmarks": {
            "a": {"metrics": {"prediction": 0.2},
                  "timing": {"p95_seconds": 1.0}},
        },
        "environment": {"python": "3.11"},
    }
    assert reproduce.functional_digest(first) == reproduce.functional_digest(second)
    assert reproduce.functional_digest(first) != reproduce.functional_digest(different)
    assert "timing" not in reproduce.strip_timings(first)["benchmarks"]["a"]


def test_reproducibility_environment_records_versions():
    environment = reproduce.environment()
    assert environment["nia"] == nia.__version__
    assert environment["python"]
    assert environment["numpy"]
    assert environment["scipy"]


def test_release_gate_reports_a_failing_command():
    gate = release_check._run_gate(
        "expected_failure", [sys.executable, "-c", "raise SystemExit(3)"])
    assert not gate["passed"]
    assert gate["returncode"] == 3
