"""Dependency planning and execution across independent and shared curve blocks."""

from dataclasses import replace

import numpy as np
import pytest

from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import CurveInterpolator, ZeroCurve
from quant_toolkit.finance.pricing.calibration import (
    Bootstrapper,
    CurveDefinition,
    GlobalSolver,
    Quote,
    calibrate,
    compile_calibration,
    deposit_helper,
    futures_helper,
    spread_helper,
    swap_helper,
)

pytestmark = [pytest.mark.unit, pytest.mark.calibration]
AS_OF = Date(2026, 6, 1)
SOFR = "USD.SOFR.1D"
FED = "USD.FEDFUND.1D"
UST = "USD.UST-OTR.1D"
CSA = "USD.STDCSA"
CME = "USD.CME"


def _ois():
    return [
        swap_helper(rate=rate, tenor=tenor, as_of=AS_OF)
        for rate, tenor in [(0.034, "1Y"), (0.039, "3Y"), (0.042, "5Y")]
    ]


def test_minimal_api_with_an_interpolation_override_and_multiple_aliases():
    helpers = _ois()
    fit = calibrate(helpers, as_of=AS_OF, solver=Bootstrapper())
    assert fit.market.frozen
    assert fit.market[SOFR].zero_curve is fit.market[CSA].zero_curve
    definition = CurveDefinition(SOFR, CurveInterpolator.RateLinear, discount_keys=(CSA, "USD.LCH"))
    plan = compile_calibration(helpers, as_of=AS_OF, targets=[definition])
    assert plan.aliases == {CSA: SOFR, "USD.LCH": SOFR}
    assert plan.groups == ((SOFR,),)
    assert plan.dependencies[SOFR] == ()
    fitted = plan.calibrate()
    assert fitted.market[SOFR].zero_curve.scheme == definition.scheme
    assert fitted.market["USD.LCH"].zero_curve is fitted.market[CSA].zero_curve
    np.testing.assert_allclose([h.residual(fitted.market) for h in helpers], 0.0, atol=1e-10)


@pytest.mark.parametrize("composite", [False, True])
def test_sofr_ois_can_fit_a_separate_clearing_house_discount_curve(composite):
    # The projection is SOFR for both sets of fixed-float swaps. The CME
    # quotes identify discounting only through the relative weights of payments.
    swaps = _ois()
    truth = calibrate(swaps, as_of=AS_OF).market
    funding = "CMECSA" if composite else "CME"
    cme_quotes = [
        swap_helper(rate=0.0, rate_index=SOFR, target=CME, funding_id=funding, tenor=t, as_of=AS_OF)
        for t in ("3Y", "5Y")
    ]
    definition = CurveDefinition(CME, discount_keys=("USD.CMECSA",) if composite else ())
    market = MarketContext(AS_OF)
    flat = definition.flat_on_pillars(market, cme_quotes)
    if composite:
        market[SOFR] = CurveDefinition(SOFR).flat_on_pillars(market, swaps, 0.03)
        market[CME] = market[SOFR].zero_curve + flat
        expected = np.array([0.001, 0.0015])
        discount = truth[SOFR].zero_curve + flat.with_params(expected)
    else:
        expected = np.array([0.035, 0.037])
        discount = flat.with_params(expected)
    truth = definition.bind(truth, discount)
    for h in cme_quotes:
        h.quote = Quote(h.implied(truth), h.quote.kind)
    plan = compile_calibration([*cme_quotes, *swaps], market=market, targets=[definition])
    assert plan.groups == ((SOFR,), (CME,))
    assert plan.dependencies[CME] == (SOFR,)
    result = plan.calibrate()
    final = result.market
    assert final[CME].zero_curve is not final[CSA].zero_curve
    if composite:
        assert final[CME].zero_curve["base"] is final[SOFR].zero_curve
        assert final[CME].zero_curve is final["USD.CMECSA"].zero_curve
    # Par rates have weak discount sensitivity, so check both rates and repricing.
    np.testing.assert_allclose(final.owned(CME)[0].params, expected, atol=1e-8, rtol=0)
    np.testing.assert_allclose([h.residual(final) for h in swaps + cme_quotes], 0.0, atol=1e-10)


def test_independent_inputs_merge_once_and_runs_are_isolated():
    class CountingSolver(GlobalSolver):
        calls = 0

        def solve(self, residual_fn, x0, *, jacobian=None):
            self.calls += 1
            return super().solve(residual_fn, x0, jacobian=jacobian)

    helpers = [
        spread_helper(rate_index=UST, over=FED, spread=0.001, tenor="3Y", as_of=AS_OF),
        deposit_helper(rate=0.034, tenor="3M", rate_index=FED, as_of=AS_OF),
        deposit_helper(rate=0.035, tenor="3M", as_of=AS_OF),
        spread_helper(rate_index="USD.XXX-FTP.1D", over=FED, spread=0.003, tenor="5Y", as_of=AS_OF),
    ]
    solver = CountingSolver()
    plan = compile_calibration(helpers, as_of=AS_OF, solver=solver)
    assert solver.calls == 0
    assert plan.groups == ((FED,), (SOFR,), (UST,), ("USD.XXX-FTP.1D",))
    assert plan.dependencies[UST] == (FED, SOFR)
    fitted = plan.calibrate()
    assert solver.calls == 4
    assert all(fit.market is fitted.market for fit in fitted.results.values())
    np.testing.assert_allclose([h.residual(fitted.market) for h in helpers], 0.0, atol=1e-10)
    helpers[0].quote = replace(helpers[0].quote, value=0.01)
    again = plan.calibrate(jacobian=True)
    assert solver.calls == 8
    assert again.results[UST].jacobian.shape == (1, 1)
    assert fitted.results[UST].jacobian is None
    np.testing.assert_array_equal(again.market.owned(UST)[0].params, fitted.market.owned(UST)[0].params)


def test_callable_convexity_can_read_another_target():
    future = futures_helper(
        price=96,
        contract="SR3",
        month="Z26",
        as_of=AS_OF,
        convexity=lambda market: 0.01 * market[FED].zero_curve.params[0],
    )
    deposit = deposit_helper(rate=0.035, tenor="3M", rate_index=FED, as_of=AS_OF)
    plan = compile_calibration([future, deposit], as_of=AS_OF)
    assert plan.groups == ((FED,), (SOFR,))
    assert abs(future.residual(plan.calibrate().market)) < 1e-10


def test_external_funding_alias_resolves_to_the_registered_owner():
    external = ZeroCurve.constant(0.03, 365.0)
    market = MarketContext(AS_OF, {"USD.LCH": external, CSA: external})
    plan = compile_calibration(_ois(), market=market)
    assert plan.aliases == {CSA: "USD.LCH"}
    assert plan.dependencies[SOFR] == ("USD.LCH",)
    assert plan.calibrate().market[CSA].zero_curve is external


def test_registered_discount_curve_takes_precedence_and_is_held_fixed():
    external = ZeroCurve.constant(0.02, 365.0)
    market = MarketContext(AS_OF, {CSA: external})
    plan = compile_calibration(_ois(), market=market)
    assert plan.dependencies[SOFR] == (CSA,)
    assert "External USD.STDCSA" in plan.explain()
    fit = plan.calibrate()
    assert fit.market[CSA].zero_curve is external
    assert fit.market[SOFR].zero_curve is not external
    assert not market.frozen and SOFR not in market
    with pytest.raises(ValueError, match="conflicting discount alias"):
        compile_calibration(_ois(), market=market, targets=[CurveDefinition(SOFR, discount_keys=(CSA,))])


def test_reject_invalid_and_ambiguous_plans_before_solving():
    with pytest.raises(ValueError, match="as_of or market"):
        compile_calibration(_ois())
    with pytest.raises(ValueError, match="market date"):
        compile_calibration(_ois(), market=MarketContext(AS_OF), as_of=Date(2026, 6, 2))
    with pytest.raises(ValueError, match="at least one"):
        compile_calibration([], as_of=AS_OF)
    with pytest.raises(KeyError, match="USD.STDCSA"):
        compile_calibration([swap_helper(rate=0.04, rate_index=FED, as_of=AS_OF)], as_of=AS_OF)
    with pytest.raises(KeyError, match="USD.CME"):
        compile_calibration([swap_helper(rate=0.04, funding_id="CME", as_of=AS_OF)], as_of=AS_OF)
    with pytest.raises(ValueError, match="no instruments"):
        compile_calibration(_ois(), as_of=AS_OF, targets=[CurveDefinition(FED)])
    with pytest.raises(ValueError, match="duplicate"):
        compile_calibration(_ois(), as_of=AS_OF, targets=[CurveDefinition(SOFR)] * 2)
    with pytest.raises(ValueError, match="invalid discount alias"):
        compile_calibration(_ois(), as_of=AS_OF, targets=[CurveDefinition(SOFR, discount_keys=(FED,))])
    with pytest.raises(ValueError, match="non-finite"):
        compile_calibration([swap_helper(rate=np.nan, as_of=AS_OF)], as_of=AS_OF)
    with pytest.raises(ValueError, match="strictly increasing"):
        compile_calibration(_ois() * 2, as_of=AS_OF)
