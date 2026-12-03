import json

import numpy as np
import pytest

from nia.__main__ import main
from nia.data import (
    CallableExperimentAdapter,
    ColumnSpec,
    Dataset,
    DatasetRegistry,
    DatasetSchema,
    HistoricalDatasetAdapter,
    SimulationAdapter,
    airfoil_schema,
    available_datasets,
    check_perfect_correlation,
    check_schema_leakage,
    check_temporal_leakage,
    load_airfoil_dataset,
    load_dataset,
    load_trees_dataset,
    read_arrow,
    read_csv,
    read_parquet,
    read_whitespace,
    run_leakage_checks,
    trees_schema,
)
from nia.core.evidence import summarize_data
from nia.data.pipeline import DataResearchPipeline
from nia.domains import IdealGasDomain


def _toy_schema() -> DatasetSchema:
    return DatasetSchema(
        name="toy",
        columns=[ColumnSpec("x", "m", "input", 0.0, 10.0),
                 ColumnSpec("y", "m", "target")],
        target="y",
    )


def _toy_dataset(n: int = 20) -> Dataset:
    x = np.linspace(0.0, 10.0, n)
    return Dataset("toy", _toy_schema(), {"x": x, "y": 2.0 * x})


def test_schema_validation_and_units():
    schema = _toy_schema()
    assert schema.inputs() == ["x"]
    assert schema.bounds() == {"x": (0.0, 10.0)}
    problems = schema.validate_data({"x": np.array([1.0]), "y": np.array([2.0]),
                                     "extra": np.array([3.0])})
    assert any("unexpected columns" in p for p in problems)
    problems = schema.validate_data({"x": np.array([11.0]), "y": np.array([2.0])})
    assert any("above maximum" in p for p in problems)
    with pytest.raises(ValueError):
        DatasetSchema("bad", [ColumnSpec("x", "m", "input")], target="x")


def test_dataset_rejects_two_dimensional_columns():
    with pytest.raises(ValueError):
        Dataset("bad", _toy_schema(),
                {"x": np.ones((2, 2)), "y": np.ones((2, 2))})


def test_csv_and_whitespace_readers(tmp_path):
    schema = _toy_schema()
    csv_path = tmp_path / "toy.csv"
    csv_path.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    dataset = read_csv(csv_path, schema)
    assert dataset.n_rows == 2
    assert np.allclose(dataset.column("y"), [2.0, 4.0])

    dat_path = tmp_path / "toy.dat"
    dat_path.write_text("1 2\n3 4\n", encoding="utf-8")
    dataset = read_whitespace(dat_path, schema)
    assert dataset.n_rows == 2


def test_dataset_split_and_evidence():
    dataset = _toy_dataset(20)
    train_idx, validation_idx, test_idx = dataset.split_indices(
        0.2, 0.2, np.random.default_rng(0))
    assert len(train_idx) + len(validation_idx) + len(test_idx) == dataset.n_rows
    assert not (set(train_idx) & set(validation_idx))
    assert not (set(train_idx) & set(test_idx))
    train, validation, test = dataset.split(0.2, 0.2, np.random.default_rng(0))
    assert (train.n_rows, validation.n_rows, test.n_rows) == (
        len(train_idx), len(validation_idx), len(test_idx))

    strat_train, strat_validation, strat_test = dataset.stratified_split("x", folds=5)
    assert strat_test.n_rows == 4
    assert strat_validation.n_rows == 4
    assert strat_train.n_rows == 12

    evidence = dataset.to_evidence("ev", "toy evidence")
    assert evidence.n_observations == 20
    assert evidence.context["target"] == "y"


def test_evidence_archive_is_bounded_and_summarized():
    dataset = load_airfoil_dataset()
    evidence = dataset.to_evidence("ev_air", max_rows=16)
    assert evidence.n_observations <= 16
    assert evidence.context["n_rows"] == dataset.n_rows
    assert evidence.context["sampled"] is True
    assert set(evidence.data) == set(dataset.data)
    summary = evidence.context["summary"]["frequency"]
    assert summary["min"] == pytest.approx(float(np.min(dataset.column("frequency"))))
    assert summary["max"] == pytest.approx(float(np.max(dataset.column("frequency"))))

    full = dataset.to_evidence("ev_full", max_rows=dataset.n_rows)
    assert full.n_observations == dataset.n_rows
    assert full.context["sampled"] is False


def test_summarize_data_keeps_first_last_and_extremes():
    sample, summary = summarize_data({"x": np.arange(1000.0)}, max_rows=10)
    assert sample["x"].size <= 10
    assert sample["x"][0] == 0.0
    assert sample["x"][-1] == 999.0
    assert summary["n_rows"] == 1000
    assert summary["sampled"] is True
    assert summary["summary"]["x"]["max"] == 999.0


def test_registry_persistence(tmp_path):
    path = tmp_path / "registry.db"
    registry = DatasetRegistry(path)
    registry.register(_toy_dataset(), path="toy.csv")
    registry.close()
    reopened = DatasetRegistry(path)
    record = reopened.get("toy")
    assert record.schema.target == "y"
    assert record.path == "toy.csv"
    assert [r.name for r in reopened.list()] == ["toy"]
    assert reopened.stats()["datasets"] == 1
    assert reopened.remove("toy")
    with pytest.raises(KeyError):
        reopened.get("toy")
    reopened.close()


def test_leakage_checks():
    leaky_schema = DatasetSchema(
        "leaky",
        [ColumnSpec("y_log", "m", "input"),
         ColumnSpec("y", "m", "target")],
        target="y",
    )
    findings = check_schema_leakage(leaky_schema)
    assert any(f.kind == "target_name_leakage" for f in findings)

    dataset = _toy_dataset()
    findings = check_perfect_correlation(dataset)
    assert any(f.kind == "perfect_correlation" for f in findings)

    temporal_schema = DatasetSchema(
        "temporal",
        [ColumnSpec("t", "s", "time"), ColumnSpec("x", "m", "input"),
         ColumnSpec("y", "m", "target")],
        target="y",
    )
    temporal = Dataset(
        "temporal", temporal_schema,
        {"t": np.arange(10.0), "x": np.arange(10.0),
         "y": np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])},
    )
    findings = check_temporal_leakage(
        temporal, "t", np.array([5, 6, 7]), np.array([0, 1, 2]))
    assert any(f.kind == "temporal_leakage" for f in findings)
    report = run_leakage_checks(temporal, np.array([0, 1]), np.array([8, 9]))
    assert report.passed


def test_adapters():
    simulation = SimulationAdapter(IdealGasDomain())
    observed = simulation.observe(5, np.random.default_rng(0))
    assert observed["P"].size == 5
    assert simulation.run({"T": 300.0, "V": 0.02})["P"] == pytest.approx(
        8.314 * 300.0 / 0.02)
    assert simulation.can_intervene

    historical = HistoricalDatasetAdapter(_toy_dataset(10))
    assert historical.observe(3, np.random.default_rng(0))["y"].size == 3
    assert not historical.can_intervene
    with pytest.raises(RuntimeError):
        historical.run({"x": 1.0})

    callable_adapter = CallableExperimentAdapter(
        ["x"], "y", {"x": (0.0, 1.0)}, lambda point: 2.0 * point["x"])
    measured = callable_adapter.observe(5, np.random.default_rng(0))
    assert np.allclose(measured["y"], 2.0 * measured["x"])
    assert callable_adapter.run({"x": 0.5})["y"] == pytest.approx(1.0)


def test_bundled_datasets_load():
    assert set(available_datasets()) == {"airfoil", "trees"}
    airfoil = load_airfoil_dataset()
    assert airfoil.n_rows == 1503
    assert airfoil.schema.target == "sound_pressure_level"
    assert airfoil_schema().target == "sound_pressure_level"
    trees = load_trees_dataset()
    assert trees.n_rows == 31
    assert trees.schema.target == "Volume"
    assert trees_schema().target == "Volume"
    assert load_dataset("trees").name == "trees"


def test_parquet_and_arrow_roundtrip(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    feather = pytest.importorskip("pyarrow.feather")
    schema = _toy_schema()
    table = pa.table({"x": np.array([1.0, 2.0]), "y": np.array([2.0, 4.0])})

    parquet_path = tmp_path / "toy.parquet"
    pq.write_table(table, parquet_path)
    dataset = read_parquet(parquet_path, schema)
    assert np.allclose(dataset.column("y"), [2.0, 4.0])

    arrow_path = tmp_path / "toy.arrow"
    with pa.OSFile(str(arrow_path), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
    dataset = read_arrow(arrow_path, schema)
    assert np.allclose(dataset.column("x"), [1.0, 2.0])

    feather_path = tmp_path / "toy.feather"
    feather.write_feather(table, feather_path)
    dataset = read_arrow(feather_path, schema)
    assert np.allclose(dataset.column("y"), [2.0, 4.0])


def test_real_data_pipeline_on_trees():
    dataset = load_trees_dataset()
    pipeline = DataResearchPipeline(
        dataset, rng=np.random.default_rng(0), registry=DatasetRegistry(),
        stratify_by="Girth")
    result = pipeline.run()
    assert [s.name for s in result.steps] == [
        "observe", "validate", "split", "discover", "select",
        "falsify", "calibrate", "evaluate"]
    assert result.mechanism is not None
    assert result.mechanism.validate() == []
    assert result.leakage["passed"]
    assert result.falsification["passed"]
    assert result.terms["prediction"] < 0.5
    assert result.registry_record is not None
    assert result.registry_record["name"] == "trees"


def test_real_data_pipeline_reports_failure_on_hard_dataset():
    dataset = load_airfoil_dataset()
    pipeline = DataResearchPipeline(
        dataset, rng=np.random.default_rng(0), stratify_by="frequency")
    result = pipeline.run()
    assert result.mechanism is not None
    assert result.leakage["passed"]
    assert not result.falsification["passed"]
    assert result.terms["prediction"] > 0.5


def test_cli_dataset_report(capsys):
    assert main(["--dataset", "trees", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dataset"] == "trees"
    assert payload["leakage"]["passed"]
    assert payload["mechanism"] is not None
