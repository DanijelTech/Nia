import json

import numpy as np
import pytest

from nia.expression import Binary, Const, Expr, Param, Unary, Var, evaluate_arrays


def test_evaluate_and_metadata():
    e = Binary("mul", Param("a"), Binary("pow", Var("x"), Const(2)))
    out = e.evaluate({"a": 2.0, "x": np.array([1.0, 2.0, 3.0])})
    assert np.allclose(out, [2.0, 8.0, 18.0])
    assert e.variables() == {"x"}
    assert e.parameters() == {"a"}
    assert e.complexity() == 5


def test_serialisation_roundtrip():
    e = Binary("div", Unary("sin", Var("x")), Const(2.0))
    restored = Expr.from_dict(json.loads(json.dumps(e.to_dict())))
    assert str(restored) == str(e)
    assert np.allclose(restored.evaluate({"x": 1.0}), e.evaluate({"x": 1.0}))


def test_unknown_operator_rejected():
    with pytest.raises(ValueError):
        Binary("nope", Const(1.0), Const(2.0))
    with pytest.raises(ValueError):
        Unary("nope", Const(1.0))


def test_evaluate_arrays_broadcasts_constants():
    e = Binary("add", Var("x"), Const(1.0))
    out = evaluate_arrays(e, {"x": np.array([1.0, 2.0, 3.0])})
    assert np.allclose(out, [2.0, 3.0, 4.0])


def test_missing_variable_raises():
    with pytest.raises(KeyError):
        Var("x").evaluate({})
