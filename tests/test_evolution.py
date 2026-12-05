import json

import numpy as np
import pytest

from nia.core.mechanism import Entity, Law, Mechanism, ValidityCondition
from nia.evolution import (
    EvolutionArchive, EvolutionConfig, EvolutionEngine, EvolutionEvaluation,
    EvolutionTerms, LineageStore, MechanismGenome, MechanismVariator,
    VariationConfig, evaluate_mechanism, select_parent, select_survivors,
)
from nia.expression import Binary, Const, Param, Unary, Var
from nia.uncertainty import Gaussian


def _world():
    rng = np.random.default_rng(0)
    x = np.linspace(0.2, 3.0, 120)
    u = x ** 2
    z = np.sin(u) + rng.normal(0.0, 0.01, x.size)
    data = {"x": x, "u": u, "z": z}
    square = Mechanism(
        id="square", name="square", domain="synthetic",
        entities=[Entity("x"), Entity("u")],
        laws=[Law("square", ["x"], ["u"],
                  {"u": Binary("mul", Param("a"),
                               Binary("pow", Var("x"), Const(2.0)))},
                  {"a": Gaussian([1.0], [[1e-6]])}, form="power_law")],
        causal_edges=[("x", "u")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 3.0)])
    sine = Mechanism(
        id="sine", name="sine", domain="synthetic",
        entities=[Entity("u"), Entity("z")],
        laws=[Law("sine", ["u"], ["z"],
                  {"z": Binary("mul", Param("b"), Unary("sin", Var("u")))},
                  {"b": Gaussian([1.0], [[1e-6]])}, form="sine_law")],
        causal_edges=[("u", "z")],
        validity_conditions=[ValidityCondition.in_range("u", 0.0, 9.0)])
    return data, square, sine


def _seeds(square: Mechanism, sine: Mechanism):
    return [
        MechanismGenome.from_mechanism(square, "seed_a"),
        MechanismGenome.from_mechanism(sine, "seed_b"),
    ]


def _evaluation(genome_id: str, total: float,
                passed: bool = True) -> EvolutionEvaluation:
    return EvolutionEvaluation(
        genome_id=genome_id,
        terms=EvolutionTerms(
            prediction=0.0, complexity=0.0, falsification=0.0,
            explanatory_depth=1.0, validity_coverage=1.0, novelty=1.0,
            total=total),
        passed_falsification=passed,
    )


def _engine(data, seeds, *, generations=10, offspring=4,
            max_evaluations=100, seed=0):
    archive = EvolutionArchive(20)

    def evaluator(genome):
        return evaluate_mechanism(
            genome, data, "z", input_names=["x"], archive=archive)

    variator = MechanismVariator(
        VariationConfig(), rng=np.random.default_rng(seed + 1),
        data=data, target="z")
    engine = EvolutionEngine(
        seeds, evaluator, variator,
        config=EvolutionConfig(
            population_size=8, generations=generations,
            offspring_per_generation=offspring,
            max_evaluations=max_evaluations, archive_size=20, seed=seed),
        archive=archive)
    return engine, archive


def test_genome_round_trip_fingerprint_and_child_metadata():
    _, square, _ = _world()
    genome = MechanismGenome.from_mechanism(square, "g0")
    restored = MechanismGenome.from_dict(genome.to_dict())
    assert restored.genome_id == "g0"
    assert restored.fingerprint == genome.fingerprint
    child = genome.child(square, "test", "copy")
    assert child.generation == 1
    assert child.parents == ("g0",)
    assert child.mutation_log == ("copy",)
    bad = Mechanism(id="bad", name="bad", domain="d",
                    entities=[Entity("x")],
                    laws=[Law("l", ["missing"], ["y"], {"y": Var("missing")})])
    with pytest.raises(ValueError):
        MechanismGenome.from_mechanism(bad, "bad")


def test_parameter_and_validity_mutations_keep_mechanism_valid():
    _, square, _ = _world()
    genome = MechanismGenome.from_mechanism(square, "g0")
    variator = MechanismVariator(rng=np.random.default_rng(0))
    parameter_child = variator.mutate_parameters(genome)
    assert parameter_child is not None
    assert parameter_child.mechanism.validate() == []
    assert parameter_child.fingerprint != genome.fingerprint
    validity_child = variator.mutate_validity(genome)
    assert validity_child is not None
    assert validity_child.mechanism.validate() == []
    assert validity_child.mechanism.validity_conditions != genome.mechanism.validity_conditions


def test_edge_toggle_and_law_mutation():
    data, square, _ = _world()
    genome = MechanismGenome.from_mechanism(square, "g0")
    variator = MechanismVariator(
        rng=np.random.default_rng(2), data=data, target="z")
    edge_child = variator.toggle_edge(genome)
    assert edge_child is not None
    assert edge_child.mechanism.validate() == []
    assert edge_child.mechanism.causal_edges != genome.mechanism.causal_edges
    law_child = variator.mutate_law(genome)
    assert law_child is not None
    assert law_child.mechanism.validate() == []
    assert str(law_child.mechanism.laws[0].expressions["u"]) != str(
        genome.mechanism.laws[0].expressions["u"])


def test_compose_and_crossover():
    _, square, sine = _world()
    left = MechanismGenome.from_mechanism(square, "a")
    right = MechanismGenome.from_mechanism(sine, "b")
    variator = MechanismVariator(rng=np.random.default_rng(0))
    composite = variator.compose(left, right)
    assert composite is not None
    assert len(composite.mechanism.laws) == 2
    assert set(composite.mechanism.derived_from) == {"sine", "square"}
    assert composite.mechanism.predict({"x": 1.0}).valid

    sine_alt = Mechanism(
        id="sine_alt", name="sine_alt", domain="synthetic",
        entities=[Entity("u"), Entity("z")],
        laws=[Law("sine_alt", ["u"], ["z"],
                  {"z": Binary("mul", Param("c"), Unary("cos", Var("u")))},
                  {"c": Gaussian([1.0], [[1e-6]])}, form="sine_law")],
        causal_edges=[("u", "z")],
        validity_conditions=[ValidityCondition.in_range("u", 0.0, 9.0)])
    alt = MechanismGenome.from_mechanism(sine_alt, "alt")
    crossed = variator.crossover(right, alt)
    assert crossed is not None
    assert crossed.mechanism.validate() == []
    assert "cos" in str(crossed.mechanism.laws[-1].expressions["z"])


def test_archive_is_bounded_and_reports_novelty():
    _, square, _ = _world()
    archive = EvolutionArchive(max_size=2)
    genome = MechanismGenome.from_mechanism(square, "g0")
    archive.add(genome, _evaluation("g0", 1.0))
    assert archive.novelty(genome) == pytest.approx(0.0)
    for index in range(5):
        child = MechanismGenome.from_mechanism(
            square, f"g{index + 1}")
        archive.add(child, _evaluation(child.genome_id, float(index)))
    assert len(archive) <= 2
    assert 0.0 <= archive.novelty(genome) <= 1.0
    assert archive.best() is not None


def test_selection_prefers_the_falsification_survivor():
    _, square, _ = _world()
    good = MechanismGenome.from_mechanism(square, "good")
    bad = MechanismGenome.from_mechanism(square, "bad")
    population = [(good, _evaluation("good", 0.1, True)),
                  (bad, _evaluation("bad", 0.9, False))]
    selected = select_parent(population, np.random.default_rng(0),
                             tournament_size=2)
    assert selected[0].genome_id == "good"
    survivors = select_survivors(population, 1)
    assert survivors[0][0].genome_id == "good"


def test_engine_discovers_a_two_level_mechanism():
    data, square, sine = _world()
    engine, _ = _engine(data, _seeds(square, sine))
    report = engine.run()
    assert report.best is not None
    assert report.best_evaluation is not None
    assert report.best_evaluation.passed_falsification
    assert report.best_evaluation.terms.prediction < 0.1
    assert report.best_evaluation.terms.total < 0.2
    assert (report.best.mechanism.derived_from
            or len(report.best.mechanism.laws) > 1)
    prediction = report.best.mechanism.predict({"x": 1.0})
    assert prediction.valid
    assert prediction.values["z"] == pytest.approx(
        float(np.sin(1.0)), abs=0.1)
    assert report.archive["entries"]
    assert report.lineage["records"]
    json.dumps(report.to_dict(), default=str)


def test_engine_respects_evaluation_budget_and_kill_switch():
    data, square, sine = _world()
    engine, _ = _engine(
        data, _seeds(square, sine), generations=10, max_evaluations=2)
    report = engine.run()
    assert report.evaluations <= 2
    assert report.stopped_because == "max_evaluations"
    stopped, _ = _engine(
        data, _seeds(square, sine), generations=10, max_evaluations=100)
    stopped.stop_requested = lambda: True
    report = stopped.run()
    assert report.stopped_because == "kill_switch"
    assert report.generations == 0


def test_lineage_is_bounded():
    store = LineageStore(max_records=2)
    _, square, _ = _world()
    for index in range(3):
        genome = MechanismGenome.from_mechanism(square, f"g{index}")
        store.add(genome, _evaluation(f"g{index}", float(index)))
    assert len(store.records) == 2
    assert store.records[-1].genome_id == "g2"


def test_evaluation_rewards_explanatory_structure_over_prediction_only():
    data, square, sine = _world()
    variator = MechanismVariator(rng=np.random.default_rng(0))
    composite = variator.compose(
        MechanismGenome.from_mechanism(square, "a"),
        MechanismGenome.from_mechanism(sine, "b"))
    assert composite is not None
    direct = Mechanism(
        id="direct", name="direct", domain="synthetic",
        entities=[Entity("x"), Entity("z")],
        laws=[Law("direct", ["x"], ["z"],
                  {"z": Unary("sin", Binary("pow", Var("x"), Const(2.0)))},
                  {}, form="sine_law")])
    direct_genome = MechanismGenome.from_mechanism(direct, "direct")
    composite_eval = evaluate_mechanism(
        composite, data, "z", input_names=["x"])
    direct_eval = evaluate_mechanism(
        direct_genome, data, "z", input_names=["x"])
    assert composite_eval.terms.prediction == pytest.approx(
        direct_eval.terms.prediction, rel=1e-6)
    assert composite_eval.terms.explanatory_depth > direct_eval.terms.explanatory_depth
    assert composite_eval.terms.total < direct_eval.terms.total


def test_engine_records_selection_and_rejection_decisions():
    data, square, sine = _world()
    engine, _ = _engine(data, _seeds(square, sine))
    report = engine.run()
    assert report.decisions
    assert any(decision["selected"] for decision in report.decisions)
    assert any(not decision["selected"] for decision in report.decisions)
    assert all(decision["reason"] for decision in report.decisions)
    assert report.to_dict()["decisions"]
