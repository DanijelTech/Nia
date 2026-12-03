import json
from pathlib import Path

import pytest

from benchmarks.nia_bench import (
    CATEGORIES,
    MEASUREMENT,
    UNDERSTANDING,
    BenchResult,
    TaskResult,
    main,
    run_benchmark,
)
from benchmarks.run import _percentile, compare_performance, compare_reports

BENCHMARKS_DIR = Path(__file__).resolve().parents[1] / "benchmarks"


def test_nia_bench_has_required_tasks_and_passes():
    result = run_benchmark(seed=0)
    names = [task.name for task in result.tasks]
    assert names == [
        "prediction", "causality", "intervention", "calibration",
        "transfer", "exploration", "compression", "cross_domain_transfer",
        "real_data_trees", "laws", "causal_phase3"]
    assert len(names) >= 3
    assert all(task.passed for task in result.tasks)
    summary = result.summary()
    assert summary["failed"] == 0
    assert summary["understanding_pass_rate"] == 1.0
    assert "measurement" in summary["by_category"]
    assert summary["by_category"]["understanding"]["passed"] >= 5


def test_task_result_requires_an_explicit_category():
    with pytest.raises(TypeError):
        TaskResult("t", "metric", 0.0, 0.0, True)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        TaskResult("t", "metric", 0.0, 0.0, True, category="guess")


def test_bench_partitions_measurement_and_understanding_explicitly():
    result = run_benchmark(seed=0)
    by_name = {task.name: task.category for task in result.tasks}
    assert {name for name, category in by_name.items()
            if category == MEASUREMENT} == {
        "prediction", "calibration", "exploration", "real_data_trees"}
    assert {name for name, category in by_name.items()
            if category == UNDERSTANDING} == {
        "causality", "intervention", "transfer", "compression",
        "cross_domain_transfer", "laws", "causal_phase3"}
    assert set(by_name.values()) <= CATEGORIES


def test_measurement_tasks_never_enter_understanding_pass_rate():
    measurement = TaskResult(
        "m", "metric", 0.0, 0.0, False, category=MEASUREMENT)
    understanding_pass = TaskResult(
        "u_pass", "metric", 0.0, 0.0, True, category=UNDERSTANDING)
    understanding_fail = TaskResult(
        "u_fail", "metric", 0.0, 0.0, False, category=UNDERSTANDING)

    only_measurement = BenchResult(0, [measurement]).summary()
    assert only_measurement["understanding_pass_rate"] == 0.0
    assert only_measurement["by_category"][MEASUREMENT]["total"] == 1

    mixed = BenchResult(0, [measurement, understanding_pass]).summary()
    assert mixed["understanding_pass_rate"] == 1.0

    mixed = BenchResult(0, [measurement, understanding_fail]).summary()
    assert mixed["understanding_pass_rate"] == 0.0


def test_percentile_uses_nearest_rank():
    assert _percentile([1.0], 0.95) == 1.0
    assert _percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.5) == 3.0
    assert _percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.95) == 5.0
    with pytest.raises(ValueError):
        _percentile([], 0.95)
    with pytest.raises(ValueError):
        _percentile([1.0], 0.0)


def test_performance_budgets_cover_every_committed_workload():
    baseline = json.loads(
        (BENCHMARKS_DIR / "baseline.json").read_text(encoding="utf-8"))
    budgets = json.loads(
        (BENCHMARKS_DIR / "budgets.json").read_text(encoding="utf-8"))
    workloads = budgets["workloads"]
    assert set(workloads) == set(baseline["benchmarks"])
    for name, payload in baseline["benchmarks"].items():
        p95 = payload["timing"]["p95_seconds"]
        assert p95 <= workloads[name]


def test_compare_performance_flags_violations_and_missing_budgets():
    report = {"benchmarks": {
        "fast": {"timing": {"p95_seconds": 0.5}},
        "slow": {"timing": {"p95_seconds": 2.0}},
    }}
    budgets = {"workloads": {"fast": 1.0, "slow": 1.0}}
    problems = compare_performance(report, budgets)
    assert len(problems) == 1 and "slow" in problems[0]

    problems = compare_performance(report, {"workloads": {"fast": 1.0}})
    assert any("no performance budget" in problem for problem in problems)

    problems = compare_performance(
        report, {"workloads": {"fast": 1.0, "slow": 1.0, "extra": 1.0}})
    assert any("budget without a benchmark" in problem for problem in problems)

    with pytest.raises(ValueError):
        compare_performance(report, {"workloads": {}})


def test_baseline_comparison_ignores_timing_and_detects_regressions():
    reference = {"benchmarks": {"task": {
        "metrics": {"value": 1.0, "passed": True},
        "timing": {"median_seconds": 0.1}}}}
    current = {"benchmarks": {"task": {
        "metrics": {"value": 1.0, "passed": True},
        "timing": {"median_seconds": 99.0}}}}
    assert compare_reports(reference, current) == []
    current["benchmarks"]["task"]["metrics"]["value"] = 1.5
    assert compare_reports(reference, current)
    current = {"benchmarks": {"task": {"metrics": {"value": 1.0}}}}
    assert any("missing" in problem for problem in compare_reports(reference, current))


def test_nia_bench_is_deterministic_and_json_safe():
    first = run_benchmark(seed=1).to_dict()
    second = run_benchmark(seed=1).to_dict()
    assert first == second
    json.dumps(first)


def test_nia_bench_cli_writes_report(tmp_path):
    output = tmp_path / "nia_bench.json"
    assert main(["--seed", "0", "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["failed"] == 0
    assert len(payload["tasks"]) == 11
