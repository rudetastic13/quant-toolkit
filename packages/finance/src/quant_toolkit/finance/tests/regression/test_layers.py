"""One rates setup pinned layer by layer, so a refactor shows which layer moved.

- **calibration**: quotes in, zero rates and quote Jacobians out, for every way of solving.
- **pricing**: one position per product on a hand-written market.
- **risk**: pillar and quote risk of the same positions on the same market.

Pricing and risk never see a calibrated curve, so a change in calibration cannot move their numbers.
That also pins what a ``RiskTemplate`` promises: it needs a market and any set of instruments, not the
instruments or the result of a calibration.

Each layer has its own expects module. Refresh only the layer you meant to change::

    REGRESSION_UPDATE_EXPECTS=1 pytest packages/finance/src/quant_toolkit/finance/tests/regression/test_layers.py -k pricing --no-cov
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from quant_toolkit.common.testing.regression import TableRegressionRunner
from quant_toolkit.finance.calibration import (
    Bootstrapper,
    CurveCalibrator,
    CurveDefinition,
    GlobalSolver,
    JointCalibrator,
    compile_calibration,
    deposit_helper,
    fra_helper,
    futures_helper,
    spread_helper,
    swap_helper,
)
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.priceable import compile_instruments
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import CurveInterpolator, YieldCurve, ZeroCurve
from quant_toolkit.finance.markets.vols import FlatVolSurface, ModelVolCube, VolNamespace, VolUnits
from quant_toolkit.finance.pricing.risk import RiskTemplate, pillar_risk
from quant_toolkit.finance.products import BasisSwap, Deposit, FixedFloatSwap, Fra, SofrFuture, Swaption

EXPECTS = "quant_toolkit.finance.tests.regression.expects"
AS_OF = Date(2026, 6, 1)
SOFR, FED, UST, CSA = "USD.SOFR.1D", "USD.FEDFUND.1D", "USD.UST-OTR.1D", "USD.STDCSA"


def _days(curve: str, dates: np.ndarray) -> list[str]:
    return [f"{curve} {date}" for date in np.datetime_as_string(dates.astype("datetime64[D]"))]


def _matrix(rows: Sequence[str], columns: list[str], values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(values, columns=columns).assign(row=rows)[["row", *columns]]


# -- calibration ------------------------------------------------------------------------


def _sofr_strip() -> list:
    return [
        deposit_helper(rate=0.0430, tenor="1M", as_of=AS_OF),
        deposit_helper(rate=0.0432, tenor="3M", as_of=AS_OF),
        fra_helper(rate=0.0440, start="6M", end="12M", as_of=AS_OF),
        futures_helper(price=95.7, contract="SR3", month="U27", as_of=AS_OF, convexity=0.0002),
        swap_helper(rate=0.0420, tenor="2Y", as_of=AS_OF),
        swap_helper(rate=0.0410, tenor="3Y", as_of=AS_OF),
        swap_helper(rate=0.0405, tenor="5Y", as_of=AS_OF),
        swap_helper(rate=0.0415, tenor="10Y", as_of=AS_OF),
    ]


@pytest.mark.calibration
class TestCalibrationLayer(TableRegressionRunner):
    expects_module = f"{EXPECTS}.layer_calibration"

    def load_inputs(self):
        self.inputs = {
            "sofr": _sofr_strip(),
            "fed": [
                swap_helper(rate_index=FED, rate=0.0410, tenor="1Y", as_of=AS_OF),
                swap_helper(rate_index=FED, rate=0.0390, tenor="5Y", as_of=AS_OF),
            ],
            "sofr_from_fed": [
                spread_helper(rate_index=FED, over=SOFR, target=SOFR, spread=0.0010, tenor="1Y", as_of=AS_OF),
                spread_helper(rate_index=FED, over=SOFR, target=SOFR, spread=0.0020, tenor="5Y", as_of=AS_OF),
            ],
            "treasury": [
                spread_helper(rate_index=UST, over=SOFR, spread=0.0005, tenor=tenor, as_of=AS_OF)
                for tenor in ("2Y", "5Y")
            ],
        }

    def execute(self):
        self._single()
        self._joint()
        self._graph()

    def test_calibration_layer(self):
        self.run_test()

    def _single(self):
        """One strip under every interpolation scheme and both solvers."""

        def fit(solver, scheme):
            definition = CurveDefinition(SOFR, scheme, discount_keys=(CSA,))
            return CurveCalibrator(self.inputs["sofr"], solver, definition).calibrate(
                MarketContext(AS_OF), jacobian=True
            )

        fits = {scheme.name: fit(GlobalSolver(), scheme) for scheme in CurveInterpolator}
        fits["Bootstrapper"] = fit(Bootstrapper(), CurveInterpolator.LogLinearDF)
        self.outputs["single"] = fits
        first = fits["LogLinearDF"]
        pillars = _days("SOFR", first.pillar_dates)
        rows = [row.instrument for row in first.rows]
        zeros = pd.DataFrame({"pillar": pillars, "instrument": rows, "quote": [row.quote for row in first.rows]})
        self.results["single_zero_rates"] = zeros.assign(**{name: f.zero_curve.params for name, f in fits.items()})
        self.results["single_jacobian_local"] = _matrix(rows, pillars, first.jacobian)
        self.results["single_jacobian_cubic"] = _matrix(rows, pillars, fits["RateCubic"].jacobian)

    def _joint(self):
        """Fed Funds swaps discount on SOFR while SOFR is quoted as a basis to Fed Funds."""
        targets = [CurveDefinition(SOFR, discount_keys=(CSA,)), CurveDefinition(FED)]
        quotes = [*self.inputs["fed"], *self.inputs["sofr_from_fed"]]
        fit = JointCalibrator(quotes, targets, GlobalSolver()).calibrate(MarketContext(AS_OF), jacobian=True)
        self.outputs["joint"] = fit
        pillars = [f"{key} {row.pillar_date}" for key, block in fit.slices.items() for row in fit.rows[block]]
        self.results["joint_zero_rates"] = pd.DataFrame({"pillar": pillars, "zero_rate": fit.solver_result.x})
        self.results["joint_jacobian"] = _matrix(pillars, pillars, fit.jacobian)

    def _graph(self):
        """A dependent chain, then a fork with every SOFR quote up one basis point."""
        quotes = [*self.inputs["treasury"], *self.inputs["fed"], *self.inputs["sofr"]]
        run = self.outputs["graph"] = compile_calibration(quotes, as_of=AS_OF).bind()
        base = run.market
        moved = run.fork({SOFR: run.quotes[SOFR] + 1e-4}).market
        tables = [
            pd.DataFrame(
                {
                    "pillar": _days(key, base[key].node_dates[1:]),
                    "zero_rate": base[key].zero_curve.params,
                    "sofr_up_1bp": moved[key].zero_curve.params,
                }
            )
            for key in (SOFR, FED, UST)
        ]
        self.results["graph_zero_rates"] = pd.concat(tables, ignore_index=True)


# -- pricing and risk -------------------------------------------------------------------


def _market() -> MarketContext:
    """Round zero rates on pillars no instrument below matches. Fed Funds is SOFR plus a spread."""
    origin = AS_OF.to_numpy()

    def curve(days, rates):
        x = np.array([0.0, *days])
        return ZeroCurve(x, np.exp(-np.array([0.0, *rates]) * x / 365.0))

    sofr = curve(
        (60, 150, 300, 600, 1000, 1500, 2500, 4000), (0.043, 0.0425, 0.042, 0.040, 0.039, 0.0385, 0.040, 0.042)
    )
    vols = VolNamespace()
    vols.bind(SOFR, ModelVolCube(FlatVolSurface(0.01), VolUnits.Normal))
    market = MarketContext(AS_OF, vols=vols)
    market[SOFR] = YieldCurve.from_registry(origin, sofr, key=SOFR)
    market[CSA] = market[SOFR]
    market[FED] = market[SOFR].zero_curve + curve((200, 900, 3000), (-0.0008, -0.0006, -0.0010))
    return market.freeze()


def _programs() -> dict[tuple[str, ...], object]:
    """One compiled program per pricer, keyed by its position labels."""
    books = [
        {
            "sofr_5y": FixedFloatSwap(notional=100e6, rate_index=SOFR, fixed_rate=0.040, tenor="5Y", as_of=AS_OF),
            "sofr_7y": FixedFloatSwap(notional=-60e6, rate_index=SOFR, fixed_rate=0.041, tenor="7Y", as_of=AS_OF),
            "fed_3y": FixedFloatSwap(notional=50e6, rate_index=FED, fixed_rate=0.039, tenor="3Y", as_of=AS_OF),
            "fed_sofr_5y": BasisSwap(
                notional=80e6,
                receive_index=FED,
                pay_index=SOFR,
                spread=-0.0005,
                spread_on="pay",
                tenor="5Y",
                as_of=AS_OF,
            ),
            "deposit_6m": Deposit(notional=10e6, rate=0.043, tenor="6M", as_of=AS_OF),
            "fra_6x12": Fra(notional=25e6, rate=0.042, start="6M", end="12M", as_of=AS_OF),
        },
        {
            "sr3_z26": SofrFuture.from_contract_month(
                contract="SR3", month="Z26", as_of=AS_OF, contracts=50, entry_price=95.8
            ),
            "sr1_u26": SofrFuture.from_contract_month(
                contract="SR1", month="U26", as_of=AS_OF, contracts=-20, entry_price=95.7
            ),
        },
        {
            "payer_1y5y": Swaption(notional=20e6, strike=0.040, expiry="1Y", swap_tenor="5Y", as_of=AS_OF, payer=True),
            "receiver_2y3y": Swaption(
                notional=20e6, strike=0.038, expiry="2Y", swap_tenor="3Y", as_of=AS_OF, payer=False
            ),
        },
    ]
    return {tuple(book): compile_instruments(list(book.values())) for book in books}


class BookRunner(TableRegressionRunner):
    """Inputs shared by the pricing and risk layers."""

    __test__ = False

    def load_inputs(self):
        self.inputs = {"market": _market(), "programs": _programs()}


class TestPricingLayer(BookRunner):
    expects_module = f"{EXPECTS}.layer_pricing"
    atol = 1e-6

    def execute(self):
        programs = self.inputs["programs"]
        self.outputs = {labels: program.price(self.inputs["market"]) for labels, program in programs.items()}
        values = [pd.DataFrame({"position": labels, "value": out.value}) for labels, out in self.outputs.items()]
        book = next(iter(programs))
        legs, flows = self.outputs[book], self.outputs[book].cashflows
        owners = [book[i] for i in programs[book].inputs.leg_instrument]
        self.results = {
            "positions": pd.concat(values, ignore_index=True),
            "legs": pd.DataFrame({"position": owners, "leg_pv": legs.leg_pv}),
            "flows": pd.DataFrame(
                {"pay_date": flows.pay_dates.astype(str), "rate": flows.rate, "df": flows.df, "pv": flows.flow_pv}
            ),
        }

    def test_pricing_layer(self):
        self.run_test()


@pytest.mark.risk
class TestRiskLayer(BookRunner):
    expects_module = f"{EXPECTS}.layer_risk"
    atol = 1e-7

    def load_inputs(self):
        super().load_inputs()
        nan = float("nan")  # a template instrument needs no market quote
        self.inputs["template"] = RiskTemplate(
            [
                deposit_helper(rate=nan, tenor="3M", as_of=AS_OF),
                fra_helper(rate=nan, start="6M", end="12M", as_of=AS_OF),
                futures_helper(price=nan, contract="SR3", month="U27", as_of=AS_OF),
                *(swap_helper(rate=nan, tenor=tenor, as_of=AS_OF) for tenor in ("3Y", "5Y", "10Y")),
                *(swap_helper(rate=nan, tenor=tenor, as_of=AS_OF, rate_index=FED) for tenor in ("1Y", "5Y")),
            ]
        )

    def execute(self):
        market = self.inputs["market"]
        bound = self.outputs["bound"] = self.inputs["template"].bind(market)
        pillars = [name for curve in bound.curves for name in _days(curve, bound.pillar_dates[curve])]
        pillar_tables, quote_tables = [], []
        for labels, program in self.inputs["programs"].items():
            risk = pillar_risk(program, market, labels=labels).aligned(bound.curves, bound.pillar_dates)
            quotes = bound.quote_risk(risk)
            self.outputs[labels] = risk, quotes
            pillar_tables.append(_matrix(labels, pillars, risk.dv01))
            quote_tables.append(quotes.to_pandas().reset_index(names="position"))
        self.results = {
            "pillar_dv01": pd.concat(pillar_tables, ignore_index=True),
            "quote_dv01": pd.concat(quote_tables, ignore_index=True),
            "template_nodes": pd.DataFrame(
                {
                    "node": bound.labels,
                    "implied": bound.implied,
                    "leverage": bound.diagnostics.leverage,
                    "unit_sensitivity": bound.unit_sensitivity,
                }
            ),
            "template_jacobian": _matrix(bound.labels, pillars, bound.jacobian),
        }

    def test_risk_layer(self):
        self.run_test()
