from nia.consistency import Conflict, ConsistencyReport
from nia.core import Entity, Law, Mechanism, Prediction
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
