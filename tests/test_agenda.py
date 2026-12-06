import numpy as np

from nia.consistency import Conflict, ConsistencyReport
from nia.core import Entity, Law, Mechanism, Prediction, ValidityCondition
from nia.core.network import MechanismNetwork
from nia.expression import Binary, Param, Var
from nia.research.agenda import ResearchAgenda
from nia.uncertainty import Gaussian


def _mechanism(mid: str = "m", evidence: list[str] | None = None,
               prediction_status: str = "untested") -> Mechanism:
    law = Law("law", ["x"], ["y"], {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    return Mechanism(
        id=mid, name=mid, domain="d", entities=[Entity("x"), Entity("y")],
        laws=[law], causal_edges=[("x", "y")],
        predictions=[Prediction("p", {"x": 1.0}, {"y": 2.0}, {"y": (1.5, 2.5)},
                                status=prediction_status)],
        evidence_ids=list(evidence or []))


def test_agenda_prioritizes_invalidated_and_untested():
    network = MechanismNetwork()
    network.add(_mechanism("m", evidence=["ev"]))
    network.invalidate("m", "contradicted")
    question = ResearchAgenda(network).next_question()
    assert question is not None
    assert question.kind == "repair"
    assert question.target == "m"


def test_agenda_requests_evidence_and_predictions():
    network = MechanismNetwork()
    mechanism = _mechanism("m")
    mechanism.predictions = []
    network.add(mechanism)
    questions = ResearchAgenda(network).questions()
    kinds = {question.kind for question in questions}
    assert "gather_evidence" in kinds
    assert "derive_predictions" in kinds


def test_agenda_reduces_uncertainty_and_resolves_conflicts():
    network = MechanismNetwork()
    mechanism = _mechanism("m", evidence=["ev"])
    mechanism.laws[0].params["a"] = Gaussian([2.0], [[0.25]])
    network.add(mechanism)
    conflict = Conflict("y", "a", "b", 5.0, "conflict")
    report = ConsistencyReport([conflict], 2, 1)
    agenda = ResearchAgenda(network, report, uncertainty_threshold=0.1)
    kinds = {question.kind for question in agenda.questions()}
    assert "reduce_uncertainty" in kinds
    assert "resolve_conflict" in kinds
    assert agenda.next_question().kind == "resolve_conflict"


def _range_mechanism(mid: str, coefficient: float = 2.0,
                     level: int = 0,
                     derived_from: list[str] | None = None) -> Mechanism:
    law = Law("law", ["x"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([coefficient], [[0.01]])})
    return Mechanism(
        id=mid, name=mid, domain="d",
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)],
        abstraction_level=level, derived_from=list(derived_from or []))


def test_agenda_probes_a_declared_validity_boundary():
    network = MechanismNetwork()
    network.add(_range_mechanism("m"))
    questions = ResearchAgenda(network).questions()
    probe = [question for question in questions
             if question.kind == "probe_validity_boundary"]
    assert probe
    assert probe[0].target == "m"
    assert probe[0].details["variable"] == "x"
    assert probe[0].details["bounds"]["x"] == [0.0, 10.0]


def test_agenda_prioritizes_cross_level_conflict_over_generic_audit():
    network = MechanismNetwork()
    network.add(_range_mechanism("micro", 2.0))
    network.add(_range_mechanism("wrong", 3.0, level=1,
                                 derived_from=["micro"]))
    questions = ResearchAgenda(network).questions()
    conflict = [question for question in questions
                if question.kind == "resolve_level_conflict"]
    assert conflict
    assert conflict[0].target == "wrong"
    assert conflict[0].details["parent"] == "micro"
    assert not any(question.kind == "cross_level_consistency"
                   and question.target == "wrong"
                   for question in questions)


def test_agenda_investigates_possible_shared_structure():
    network = MechanismNetwork()
    first = _mechanism("first", evidence=["e1"])
    first.domain = "one"
    second = _mechanism("second", evidence=["e2"])
    second.domain = "two"
    second.laws[0].form = "product_law"
    network.add(first)
    network.add(second)
    questions = ResearchAgenda(network).questions()
    assert any(question.kind == "investigate_shared_structure" for question in questions)


def _prediction_only_mechanism(mid: str, domain: str = "d") -> Mechanism:
    law = Law("law", ["x"], ["y"],
              {"y": Binary("mul", Param("a"), Var("x"))},
              {"a": Gaussian([2.0], [[0.01]])})
    return Mechanism(
        id=mid, name=mid, domain=domain,
        entities=[Entity("x"), Entity("y")], laws=[law],
        causal_edges=[("x", "y")],
        predictions=[Prediction("p", {"x": 1.0}, {"y": 2.0}, {"y": (1.5, 2.5)},
                                status="supported")],
        evidence_ids=["ev"])


def test_agenda_emits_deepen_and_metacognitive_gap_for_prediction_only():
    from nia.core.evidence import Evidence
    from nia.memory import MemoryStore
    from nia.metacognition import SelfModel

    network = MechanismNetwork()
    memory = MemoryStore()
    mechanism = _prediction_only_mechanism("m")
    network.add(mechanism)
    memory.put_mechanism(mechanism, tier=3)
    memory.put_evidence(Evidence("ev", "observation", "obs",
                                 {"x": np.array([1.0])}))
    agenda = ResearchAgenda(network, memory=memory, self_model=SelfModel())
    questions = agenda.questions()
    kinds = {question.kind for question in questions}
    assert "deepen_mechanism" in kinds
    assert "metacognitive_gap" in kinds
    falsify = [question for question in questions
               if question.kind == "falsify_aggressively"]
    assert falsify and falsify[0].score < 0.72
    assert "Prediction-only" in falsify[0].rationale
    deepen = [question for question in questions
              if question.kind == "deepen_mechanism"][0]
    assert deepen.score == 0.88


def test_agenda_requests_cross_domain_unification_and_skips_registered_pairs():
    from nia.domains import IdealGasDomain, OhmDomain

    network = MechanismNetwork()
    gas = IdealGasDomain().ground_truth_mechanism()
    ohm = OhmDomain().ground_truth_mechanism()
    network.add(gas)
    network.add(ohm)
    agenda = ResearchAgenda(network)
    kinds = {question.kind for question in agenda.questions()}
    assert "cross_domain_unification" in kinds
    principle = network.unify(gas.id, ohm.id)
    assert principle is not None
    network.register_principle(principle)
    kinds = {question.kind for question in agenda.questions()}
    assert "cross_domain_unification" not in kinds


def test_agenda_seeks_principle_for_prediction_only_member_of_weak_pair():
    from nia.core.evidence import Evidence
    from nia.memory import MemoryStore
    from nia.metacognition import SelfModel

    def mechanism(mid: str, domain: str, expression, form: str) -> Mechanism:
        law = Law("law", ["x", "z"], ["y"], {"y": expression},
                  {"a": Gaussian([1.0], [[0.01]])}, form=form)
        return Mechanism(
            id=mid, name=mid, domain=domain,
            entities=[Entity("x"), Entity("z"), Entity("y")], laws=[law],
            causal_edges=[("x", "y"), ("z", "y")],
            predictions=[Prediction("p", {"x": 1.0, "z": 1.0}, {"y": 1.0},
                                    {"y": (0.5, 1.5)}, status="supported")],
            evidence_ids=["ev"])

    ratio = mechanism(
        "ratio", "one",
        Binary("mul", Param("a"), Binary("div", Var("x"), Var("z"))),
        "ratio_law")
    product = mechanism(
        "product", "two",
        Binary("mul", Param("a"), Binary("mul", Var("x"), Var("z"))),
        "product_law")
    network = MechanismNetwork()
    memory = MemoryStore()
    for member in (ratio, product):
        network.add(member)
        memory.put_mechanism(member, tier=3)
    memory.put_evidence(Evidence("ev", "observation", "obs",
                                 {"x": np.array([1.0])}))
    agenda = ResearchAgenda(network, memory=memory, self_model=SelfModel())
    questions = agenda.questions()
    assert any(question.kind == "investigate_shared_structure"
               for question in questions)
    assert any(question.kind == "seek_deeper_principle"
               for question in questions)


def test_agenda_requests_quantification_for_lawless_qualitative_mechanism():
    from nia.core.mechanism import QualitativeRelation

    mechanism = Mechanism(
        id="qualitative", name="qualitative", domain="toy",
        entities=[Entity("x"), Entity("y")],
        laws=[],
        causal_edges=[("x", "y")],
        qualitative_relations=[QualitativeRelation("x", "y", "+", 0.9)],
        validity_conditions=[ValidityCondition.in_range("x", 0.0, 10.0)])
    network = MechanismNetwork()
    network.add(mechanism)
    questions = ResearchAgenda(network).questions()
    kinds = {question.kind for question in questions}
    assert "quantify_mechanism" in kinds
    assert "derive_predictions" not in kinds


def test_agenda_requests_compression_consistency_and_evolution():
    network = MechanismNetwork()
    mechanism = _mechanism("m", evidence=["ev"],
                           prediction_status="supported")
    mechanism.validity_conditions = [
        ValidityCondition.in_range("x", 0.0, 5.0, f"x in [0, 5] ({index})")
        for index in range(15)
    ]
    network.add(mechanism)
    parent = _mechanism("parent", evidence=["ev"],
                        prediction_status="supported")
    child = _mechanism("child", evidence=["ev"],
                       prediction_status="supported")
    child.abstraction_level = 1
    child.derived_from = ["parent"]
    network.add(parent)
    network.add(child)
    questions = ResearchAgenda(network).questions()
    kinds = {question.kind for question in questions}
    assert "compress_for_understanding" in kinds
    assert "cross_level_consistency" in kinds
    assert "evolve_mechanisms" in kinds


def test_agenda_does_not_repeat_evolution_after_an_attempt():
    network = MechanismNetwork()
    mechanism = _mechanism("m", evidence=["ev"],
                           prediction_status="supported")
    mechanism.limitations.append("evolution attempted; no improvement")
    network.add(mechanism)
    questions = ResearchAgenda(network).questions()
    assert not any(question.kind == "evolve_mechanisms"
                   and question.target == "m" for question in questions)


def test_agenda_keys_prediction_derivation_by_mechanism_revision():
    from nia.research.autonomy import task_id_for_question

    network = MechanismNetwork()
    mechanism = _mechanism("m")
    mechanism.predictions = []
    network.add(mechanism)
    first = next(question for question in ResearchAgenda(network).questions()
                 if question.kind == "derive_predictions")
    assert first.details["revision"] == 1
    mechanism.revision = 2
    second = next(question for question in ResearchAgenda(network).questions()
                  if question.kind == "derive_predictions")
    assert second.details["revision"] == 2
    assert task_id_for_question(first) != task_id_for_question(second)


def test_agenda_requests_a_reasoning_audit():
    network = MechanismNetwork()
    network.add(_mechanism("m", evidence=["ev"]))
    questions = ResearchAgenda(network).questions()
    assert any(question.kind == "audit_reasoning"
               and question.target == "m" for question in questions)
