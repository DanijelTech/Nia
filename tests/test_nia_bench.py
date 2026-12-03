import json

from benchmarks.nia_bench import main, run_benchmark
from benchmarks.run import compare_reports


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
