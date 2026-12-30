"""The regression runner orders its steps, reports moved numbers and rewrites expects only on request."""

import sys
import unittest

import pandas as pd
import pytest

from quant_toolkit.common.testing.regression import UPDATE_ENV, RegressionRunner, TableRegressionRunner

pytestmark = pytest.mark.unit
TABLE = pd.DataFrame({"tenor": ["1Y", "2Y"], "rate": [0.04, 0.041], "pv": [1e6, -2e6]})


class Steps(RegressionRunner):
    __test__ = False

    def setup_test(self):
        self.calls = ["setup_test"]

    def load_inputs(self):
        self.calls.append("load_inputs")

    def load_expects(self):
        self.calls.append("load_expects")

    def execute(self):
        self.calls.append("execute")

    def compare(self):
        self.calls.append("compare")

    def update_expects(self):
        self.calls.append("update_expects")


class Tables(TableRegressionRunner):
    __test__ = False

    def load_inputs(self):
        self.inputs = {"table": self.table}

    def execute(self):
        self.results = {"rates": self.inputs["table"]}


@pytest.fixture
def module(tmp_path, monkeypatch):
    """Dotted path of an expects module, not written yet, in an empty importable package."""
    package = tmp_path / "regression_testing_expects"
    package.mkdir()
    (package / "__init__.py").touch()
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delenv(UPDATE_ENV, raising=False)
    yield f"{package.name}.stored"
    for name in [name for name in sys.modules if name.startswith(package.name)]:
        del sys.modules[name]


def _run(module, table, **settings):
    case = type("Case", (Tables,), {"expects_module": module, "table": table, **settings})()
    case.setUp()
    case.run_test()


def test_steps_run_in_order_and_a_refresh_never_compares(monkeypatch):
    monkeypatch.delenv(UPDATE_ENV, raising=False)
    case = Steps()
    case.setUp()
    case.run_test()
    assert case.calls == ["setup_test", "load_inputs", "load_expects", "execute", "compare"]
    monkeypatch.setenv(UPDATE_ENV, "1")
    case.setUp()
    with pytest.raises(unittest.SkipTest, match="refreshed"):
        case.run_test()
    assert case.calls == ["setup_test", "load_inputs", "execute", "update_expects"]


def test_only_concrete_tests_are_collected():
    assert not RegressionRunner.__test__
    assert not TableRegressionRunner.__test__
    assert type("TestConcrete", (Tables,), {}).__test__


def test_tables_match_until_a_number_moves(module, monkeypatch):
    with pytest.raises(AssertionError, match=UPDATE_ENV):
        _run(module, TABLE)
    with monkeypatch.context() as patch:
        patch.setenv(UPDATE_ENV, "1")
        with pytest.raises(unittest.SkipTest, match="refreshed"):
            _run(module, TABLE)
    _run(module, TABLE)
    moved = TABLE.assign(rate=[0.04, 0.041 + 1e-8])
    with pytest.raises(AssertionError, match=r"rates\.rate"):
        _run(module, moved)
    _run(module, moved, atol={"rate": 1e-7, "pv": 1e-6})
    with pytest.raises(AssertionError, match="tenor"):
        _run(module, TABLE.assign(tenor=["1Y", "3Y"]))
