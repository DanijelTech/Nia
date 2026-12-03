import json

from benchmarks.law_bench import main, run_law_bench


def test_law_bench_recovers_all_reference_laws():
    result = run_law_bench(seed=0)
    names = [task.name for task in result.tasks]
    assert names == [
        "ideal_gas", "ohm", "kepler", "exponential_decay", "pendulum"]
    assert all(task.passed for task in result.tasks)
    assert result.summary()["failed"] == 0


def test_law_bench_is_deterministic_and_json_safe():
    first = run_law_bench(seed=1).to_dict()
    second = run_law_bench(seed=1).to_dict()
    assert first == second
    json.dumps(first)


def test_law_bench_cli_writes_report(tmp_path):
    output = tmp_path / "law_bench.json"
    assert main(["--seed", "0", "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["failed"] == 0
    assert len(payload["tasks"]) == 5
