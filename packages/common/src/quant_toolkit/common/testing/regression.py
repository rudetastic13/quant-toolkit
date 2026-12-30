"""Run a calculation against stored numbers, and refresh those numbers only on purpose.

:class:`RegressionRunner` fixes the steps of a regression test and leaves every step to a subclass.
:class:`TableRegressionRunner` fills in the storage and comparison for tables kept in an *expects module*,
a Python file of markdown tables that reads as a diff in review. A test then supplies its inputs and its
calculation::

    class TestSwapBook(TableRegressionRunner):
        expects_module = "quant_toolkit.finance.tests.regression.expects.swap_book"

        def load_inputs(self) -> None:
            self.inputs = {"market": market(), "swaps": swaps()}

        def execute(self) -> None:
            self.outputs["prices"] = SwapPricer().price(self.inputs["swaps"], self.inputs["market"])
            self.results["prices"] = pd.DataFrame({"pv": self.outputs["prices"].instrument_pv})

        def test_swap_book(self) -> None:
            self.run_test()

After a deliberate change, rewrite the stored numbers and review what moved::

    REGRESSION_UPDATE_EXPECTS=1 pytest path/to/test.py --no-cov

PowerShell keeps the variable for the whole session, so clear it afterwards::

    $env:REGRESSION_UPDATE_EXPECTS = 1; pytest path/to/test.py --no-cov; $env:REGRESSION_UPDATE_EXPECTS = $null

A refresh accepts whatever the code produces, so it proves nothing by itself.
"""

from __future__ import annotations

import importlib
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from quant_toolkit.common.testing import RegressionTest
from quant_toolkit.common.testing.expects_loader import ModuleLoader

UPDATE_ENV = "REGRESSION_UPDATE_EXPECTS"


class RegressionRunner(RegressionTest, ABC):
    """Load inputs and expects, execute, then compare.

    Attributes
    ----------
    inputs : dict
        What the calculation starts from, set by :meth:`load_inputs`.
    outputs : dict
        Raw objects produced by :meth:`execute`, kept for inspection when a comparison fails.
    results : dict
        The part of ``outputs`` that is pinned, in the same form as ``expects``.
    expects : dict
        The stored results, set by :meth:`load_expects`.
    """

    __test__ = False
    inputs: dict[str, Any]
    expects: dict[str, Any]
    outputs: dict[str, Any]
    results: dict[str, Any]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # pytest reads an inherited __test__, which would silently skip every subclass.
        super().__init_subclass__(**kwargs)
        cls.__test__ = cls.__dict__.get("__test__", True)

    def setUp(self) -> None:
        self.inputs, self.expects, self.outputs, self.results = {}, {}, {}, {}
        self.setup_test()

    @abstractmethod
    def setup_test(self) -> None:
        """Prepare anything the other steps need. Runs before each test."""

    @abstractmethod
    def load_inputs(self) -> None:
        """Fill ``inputs``."""

    @abstractmethod
    def load_expects(self) -> None:
        """Fill ``expects`` from storage."""

    @abstractmethod
    def execute(self) -> None:
        """Run the calculation and fill ``outputs`` and ``results``."""

    @abstractmethod
    def compare(self) -> None:
        """Fail if ``results`` differ from ``expects``."""

    @abstractmethod
    def update_expects(self) -> None:
        """Replace the stored expects with ``results``."""

    def run_test(self) -> None:
        """Run every step. With ``REGRESSION_UPDATE_EXPECTS=1``, store the results and skip the comparison."""
        self.load_inputs()
        if os.environ.get(UPDATE_ENV) == "1":
            self.execute()
            self.update_expects()
            self.skipTest("expects refreshed")
        self.load_expects()
        self.execute()
        self.compare()


class TableRegressionRunner(RegressionRunner):
    """Compare DataFrames with the tables of one expects module.

    Attributes
    ----------
    expects_module : str
        Dotted path of the expects module. A refresh rewrites the whole file, so each module belongs to
        one test. Floats are stored to 12 decimals, and table names must be valid Python identifiers.
    rtol, atol : float
        Tolerances for float columns. ``atol`` may be a mapping by column name, for tables that mix
        units. Other columns must match exactly.
    """

    __test__ = False
    expects_module: ClassVar[str]
    rtol: ClassVar[float] = 1e-10
    atol: ClassVar[float | Mapping[str, float]] = 1e-10

    def setup_test(self) -> None:
        """Nothing to prepare by default."""

    def load_expects(self) -> None:
        try:
            self.expects = ModuleLoader(self.expects_module).load()
        except ModuleNotFoundError:
            self.fail(f"no expects module {self.expects_module}; run once with {UPDATE_ENV}=1 and commit the result")

    def update_expects(self) -> None:
        package, _, name = self.expects_module.rpartition(".")
        path = Path(importlib.import_module(package).__file__).with_name(f"{name}.py")
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            ModuleLoader(self.expects_module).update(name, self.results, stream=stream)
        importlib.invalidate_caches()  # a new file is otherwise invisible to this process

    def compare(self) -> None:
        self.assertEqual(sorted(self.results), sorted(self.expects), f"tables differ from {self.expects_module}")
        for name, got in self.results.items():
            with self.subTest(table=name):
                want = self.expects[name]
                self.assertEqual(list(got.columns), list(want.columns))
                for column in got.columns:
                    if got[column].dtype.kind != "f":
                        self.assertEqual(list(got[column]), list(want[column]), column)
                        continue
                    np.testing.assert_allclose(
                        got[column].to_numpy(),
                        want[column].to_numpy(dtype=np.float64),
                        rtol=self.rtol,
                        atol=self.atol[column] if isinstance(self.atol, Mapping) else self.atol,
                        err_msg=f"{name}.{column}",
                    )
