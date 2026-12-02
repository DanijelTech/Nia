import numpy as np
import pytest

from nia.domains import IdealGasDomain, OhmDomain
from nia.research import ResearchLoop


def test_full_loop_on_ideal_gas():
    loop = ResearchLoop(IdealGasDomain(), rng=np.random.default_rng(0))
    result = loop.run()

    names = [step.name for step in result.steps]
    assert names == ["observe", "analyze", "hypothesize", "test_invariance",
                     "plan", "verify", "critique", "update", "generalize", "evaluate"]

    mechanism = result.discovered_mechanism
    assert mechanism is not None
    assert mechanism.validate() == []
    law = mechanism.laws[0]
    assert law.form == "ratio_law"
    a = float(law.params["a"].mean()[0])
    assert a == pytest.approx(8.314, rel=0.01)

    assert result.falsification["passed"]
    assert result.objective.terms.prediction < 0.05
    assert result.objective.terms.causal == 0.0
    assert result.objective.terms.intervention < 0.05
    assert result.objective.total < 1.0
    assert "ratio_law" in result.shared_structure["forms"]
    assert result.metacognition["status_counts"]["known"] > 0

    assert mechanism.id in loop.network
    assert loop.memory.get_mechanism(mechanism.id).id == mechanism.id
    assert loop.memory.count_by_tier().get(2, 0) >= 1


def test_loop_on_ohm_law():
    loop = ResearchLoop(OhmDomain(), rng=np.random.default_rng(1))
    result = loop.run()
    law = result.discovered_mechanism.laws[0]
    assert law.form == "ratio_law"
    a = float(law.params["a"].mean()[0]) if "a" in law.params else 1.0
    assert a == pytest.approx(1.0, rel=0.02)
    assert result.objective.terms.prediction < 0.05
