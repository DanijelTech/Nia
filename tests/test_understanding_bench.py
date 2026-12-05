from benchmarks.understanding_bench import run


def test_understanding_bench_beats_prediction_only_baseline():
    report = run(seed=0)
    assert report["passed"]
    assert report["mechanism_passed"] == report["total_tasks"]
    assert report["baseline_passed"] == 0
    assert report["mechanism_score"] == 1.0
    assert report["baseline_score"] == 0.0
    assert report["total_tasks"] == 6
    names = {task["name"] for task in report["tasks"]}
    assert {
        "intervention_extrapolation", "counterfactual_correctness",
        "transfer_to_shifted_regime", "composition_of_two_laws",
        "calibration_of_unknown", "sample_efficiency",
    } <= names
    assert all(task["category"] == "understanding"
               for task in report["tasks"])
