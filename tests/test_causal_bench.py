import json

from benchmarks.causal_bench import main, run_causal_bench


def test_causal_bench_passes_all_phase3_tasks():
    result = run_causal_bench(seed=0)
    names = [task.name for task in result.tasks]
    assert names == [
        "nonlinear_intervention", "nonlinear_counterfactual",
        "invertible_counterfactual", "frontdoor_identification",
        "iv_identification", "frontdoor_effect", "iv_effect",
        "sensitivity_bounds"]
    assert all(task.passed for task in result.tasks)
    assert result.summary()["failed"] == 0


def test_causal_bench_is_deterministic_and_json_safe():
    first = run_causal_bench(seed=1).to_dict()
    second = run_causal_bench(seed=1).to_dict()
    assert first == second
    json.dumps(first)


def test_causal_bench_cli_writes_report(tmp_path):
    output = tmp_path / "causal_bench.json"
    assert main(["--seed", "0", "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["failed"] == 0
    assert len(payload["tasks"]) == 8
