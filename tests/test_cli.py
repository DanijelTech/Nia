from nia.__main__ import main
from nia.core import Entity, Law, Mechanism, ValidityCondition
from nia.expression import Binary, Param, Var
from nia.memory import MemoryStore
from nia.uncertainty import Gaussian


def _mechanism() -> Mechanism:
    return Mechanism(
        id="ideal", name="ideal", domain="toy",
        entities=[Entity("T"), Entity("V"), Entity("P")],
        laws=[Law("ideal", ["T", "V"], ["P"],
                  {"P": Binary("div",
                               Binary("mul", Param("k"), Var("T")),
                               Var("V"))},
                  {"k": Gaussian([8.314], [[1e-9]])})],
        causal_edges=[("T", "P"), ("V", "P")],
        validity_conditions=[ValidityCondition.in_range("T", 200.0, 400.0),
                             ValidityCondition.in_range("V", 1.0, 2.0)])


def test_status_cli_delegates(tmp_path, capsys):
    memory_path = tmp_path / "memory.sqlite"
    memory = MemoryStore(memory_path)
    memory.put_mechanism(_mechanism(), tier=1)
    memory.close()
    journal_path = tmp_path / "journal.sqlite"
    assert main(["--status", "--memory", str(memory_path),
                 "--journal", str(journal_path)]) == 0
    output = capsys.readouterr().out
    assert "NIA understanding snapshot" in output
    assert "ideal" in output


def test_explain_cli_prints_the_law(tmp_path, capsys):
    memory_path = tmp_path / "memory.sqlite"
    memory = MemoryStore(memory_path)
    memory.put_mechanism(_mechanism(), tier=1)
    memory.close()
    assert main(["--explain", "P", "--memory", str(memory_path),
                 "--at", "T=300", "--at", "V=1"]) == 0
    output = capsys.readouterr().out
    assert "ideal" in output
    assert "P =" in output
    assert "no agreeing deeper principle" in output


def test_explain_cli_rejects_unknown_quantity(tmp_path, capsys):
    memory_path = tmp_path / "memory.sqlite"
    memory = MemoryStore(memory_path)
    memory.put_mechanism(_mechanism(), tier=1)
    memory.close()
    assert main(["--explain", "Q", "--memory", str(memory_path)]) == 1
    assert "no active mechanism produces" in capsys.readouterr().out
