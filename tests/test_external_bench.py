import json
from pathlib import Path

from benchmarks.external_bench import (
    check_against_baseline,
    run_external_bench,
)


def test_external_bench_reports_trees_success_and_airfoil_honestly():
    result = run_external_bench()
    by_name = {task.dataset: task for task in result.tasks}
    trees = by_name["trees"]
    assert trees.passed
    assert trees.beats_constant
    assert trees.falsification_passed
    assert trees.mechanism_rmse <= 1.10 * trees.linear_rmse
    airfoil = by_name["airfoil_self_noise"]
    assert airfoil.beats_constant
    assert not airfoil.passed
    assert not airfoil.falsification_passed
    assert result.passed


def test_external_bench_matches_the_committed_baseline():
    result = run_external_bench()
    baseline_path = Path("benchmarks/external_baseline.json")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert check_against_baseline(result, baseline) == []


def test_external_bench_detects_a_regression():
    result = run_external_bench()
    baseline = json.loads(
        Path("benchmarks/external_baseline.json").read_text(encoding="utf-8"))
    baseline["tasks"]["trees"]["mechanism_rmse"] = 0.01
    problems = check_against_baseline(result, baseline)
    assert any("trees" in problem for problem in problems)
