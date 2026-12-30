"""Pinned quote risk of a fixed book on a production-shaped SOFR curve and a par-swap template.

A change in the adjoint, the layout, the Jacobian, the basis or the transfer shows up here as
a number moving.  Refresh deliberately with::

    REGRESSION_UPDATE_EXPECTS=1 pytest packages/finance/src/quant_toolkit/finance/tests/regression/test_risk_template.py
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from quant_toolkit.common.testing.regression import TableRegressionRunner
from quant_toolkit.common.registry import Registry
from quant_toolkit.finance.conventions import ConventionRegistry, default_registry
from quant_toolkit.finance.dates import Date, Direction
from quant_toolkit.finance.products import FixedFloatSwap, SofrFuture
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import CurveInterpolator
from quant_toolkit.finance.calibration import (
    CurveCalibrator,
    CurveDefinition,
    GlobalSolver,
    deposit_helper,
    futures_helper,
    swap_helper,
)
from quant_toolkit.finance.pricing.pricers import FuturesPricer, SwapPricer
from quant_toolkit.finance.pricing.risk import pillar_risk
from quant_toolkit.finance.pricing.risk.template import RiskTemplate

AS_OF = Date(2026, 6, 1)
SOFR = "USD.SOFR.1D"

DEPOSITS = {"3M": 0.0431, "6M": 0.0428}
FUTURES = {"Z26": 95.78, "H27": 95.94, "M27": 96.07, "U27": 96.16, "Z27": 96.21, "H28": 96.24, "M28": 96.25}
SWAPS = {"3Y": 0.0385, "4Y": 0.0383, "5Y": 0.0384, "7Y": 0.0390, "10Y": 0.0398, "20Y": 0.0412, "30Y": 0.0415}
TEMPLATE = ("3M", "6M", "9M", "12M", "15M", "18M", "21M", "24M", "3Y", "4Y", "5Y", "7Y", "10Y", "20Y", "30Y")


def production_market() -> MarketContext:
    helpers = (
        [deposit_helper(rate=r, tenor=t, as_of=AS_OF) for t, r in DEPOSITS.items()]
        + [futures_helper(price=p, contract="SR3", month=m, as_of=AS_OF) for m, p in FUTURES.items()]
        + [swap_helper(rate=r, tenor=t, as_of=AS_OF) for t, r in SWAPS.items()]
    )
    definition = CurveDefinition(SOFR, CurveInterpolator.LogLinearDF, discount_keys=("USD.STDCSA",))
    return CurveCalibrator(helpers, GlobalSolver(), definition).calibrate(MarketContext(AS_OF)).market


def forward_registry() -> ConventionRegistry:
    """SOFR swaps generated forward: the frozen book and its 15M/18M/21M template quotes use back stubs."""
    registry = ConventionRegistry(conventions=Registry("risk template"))
    conventions = default_registry.get(SOFR)
    swap = conventions.swap
    forward = replace(
        swap,
        fixed_leg=replace(swap.fixed_leg, direction=Direction.Forward),
        float_leg=replace(swap.float_leg, direction=Direction.Forward),
    )
    registry.register("USD", "SOFR", replace(conventions, swap=forward))
    return registry


def _quote_table(risk) -> pd.DataFrame:
    frame = pd.DataFrame(risk.dv01, columns=list(risk.labels), index=list(risk.positions)).reset_index(names="position")
    frame["pillar_parallel"] = risk.pillar_parallel * 1e-4
    frame["template_parallel"] = risk.template_parallel * 1e-4
    frame["unexplained_max"] = risk.unexplained_max * 1e-4
    return frame


class TestRiskTemplateRegression(TableRegressionRunner):
    expects_module = "quant_toolkit.finance.tests.regression.expects.risk_template"
    rtol = 1e-8
    atol = 1e-6

    def load_inputs(self):
        registry = forward_registry()
        swaps = {
            "5Y recv": FixedFloatSwap(notional=100e6, rate_index=SOFR, fixed_rate=0.04, tenor="5Y", as_of=AS_OF),
            "10Y pay": FixedFloatSwap(notional=-60e6, rate_index=SOFR, fixed_rate=0.041, tenor="10Y", as_of=AS_OF),
            "18M recv": FixedFloatSwap(
                notional=30e6, rate_index=SOFR, fixed_rate=0.043, tenor="18M", as_of=AS_OF, registry=registry
            ),
        }
        futures = {
            month: SofrFuture.from_contract_month(contract="SR3", month=month, as_of=AS_OF, contracts=50)
            for month in ("Z26", "H27", "M27", "U27")
        }
        self.inputs = {
            "market": production_market(),
            "template": RiskTemplate(
                [swap_helper(rate=0.0, tenor=t, as_of=AS_OF, registry=registry) for t in TEMPLATE],
                labels=TEMPLATE,
                name="SOFR par",
            ),
            "swaps": swaps,
            "futures": futures,
        }

    def execute(self):
        market = self.inputs["market"]
        bound = self.outputs["bound"] = self.inputs["template"].bind(market)
        for name, pricer in (("swaps", SwapPricer()), ("futures", FuturesPricer())):
            book = self.inputs[name]
            program = pricer.compile(list(book.values()))
            risk = self.outputs[name] = bound.quote_risk(pillar_risk(program, market, labels=tuple(book)))
            self.results[name] = _quote_table(risk)
        self.results["template"] = pd.DataFrame(
            {
                "node": list(bound.labels),
                "leverage": bound.diagnostics.leverage,
                "unit_sensitivity": bound.unit_sensitivity,
                "implied": bound.implied,
            }
        ).assign(condition=bound.diagnostics.condition)

    def test_quote_risk(self):
        self.run_test()
