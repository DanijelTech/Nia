import pytest

from nia.discovery.units import (
    DIMENSIONLESS, JOULE, KELVIN, METRE, NEWTON, OHM, PASCAL, SECOND, VOLT,
    UnitError, assert_unit, infer_unit, law_unit_consistent, parse_unit,
)
from nia.expression import Binary, Const, Param, Unary, Var
from nia.core.mechanism import Law


def test_parse_unit_and_arithmetic():
    assert parse_unit("kg*m/s^2") == NEWTON
    assert parse_unit("J/(K)") == JOULE / KELVIN
    assert parse_unit("m^3") == METRE ** 3
    assert parse_unit("1") == DIMENSIONLESS
    with pytest.raises(UnitError):
        parse_unit("furlong")


def test_infer_ideal_gas_dimension():
    expression = Binary("mul", Param("k"),
                        Binary("div", Var("T"), Var("V")))
    environment = {"k": JOULE / KELVIN, "T": KELVIN, "V": METRE ** 3}
    assert infer_unit(expression, environment) == PASCAL


def test_infer_kepler_dimension():
    expression = Binary("mul", Param("k"),
                        Binary("pow", Var("a"), Const(3.0)))
    environment = {"k": SECOND ** 2 / (METRE ** 3), "a": METRE}
    assert infer_unit(expression, environment) == SECOND ** 2


def test_rejects_dimensionally_inconsistent_operations():
    with pytest.raises(UnitError):
        infer_unit(Binary("add", Var("x"), Var("t")),
                   {"x": METRE, "t": SECOND})
    with pytest.raises(UnitError):
        infer_unit(Unary("sin", Var("x")), {"x": METRE})
    with pytest.raises(UnitError):
        infer_unit(Binary("pow", Var("x"), Param("p")),
                   {"x": METRE, "p": DIMENSIONLESS})


def test_assert_unit_and_law_consistency():
    expression = Binary("mul", Param("p0"),
                        Binary("div", Var("V"), Var("R")))
    assert_unit(expression,
                {"p0": DIMENSIONLESS, "V": VOLT, "R": OHM},
                VOLT / OHM)
    from nia.uncertainty import Gaussian
    law = Law("ohm", ["V", "R"], ["I"], {"I": expression},
              {"p0": Gaussian([1.0], [[0.01]])})
    assert law_unit_consistent(
        law, {"V": VOLT, "R": OHM}, {"p0": DIMENSIONLESS},
        {"I": VOLT / OHM})
