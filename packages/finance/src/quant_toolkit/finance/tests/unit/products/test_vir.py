"""Trader terms, resolved legs, and swap-specific constraints."""

from dataclasses import replace

import numpy as np
import pytest

from quant_toolkit.common.object import ValidationException
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, Frequency
from quant_toolkit.finance.instruments.leg import CouponEvent, CouponSchedule, RateKind
from quant_toolkit.finance.instruments.priceable import compile_instruments
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.pricing.calibration import swap_helper
from quant_toolkit.finance.pricing.engines import has_program
from quant_toolkit.finance.pricing.types import Backend
from quant_toolkit.finance.products import BasisSwap, FixedFloatSwap, OISSwap

pytestmark = pytest.mark.unit
TERMS = dict(fixed_rate=0.04, as_of=Date(2026, 6, 1), tenor="5Y")


@pytest.mark.parametrize("notional", [1e6, -1e6, 0.0])
def test_signed_size_only_sets_direction_on_the_product(notional):
    swap = OISSwap(notional=notional, **TERMS)
    assert swap.notional == notional
    assert swap.receive_fixed == (notional >= 0)
    assert swap.fixed_leg.notional == swap.floating_leg.notional == abs(notional)
    assert swap.fixed_leg is (swap.receive_leg if notional >= 0 else swap.pay_leg)
    assert swap.rate_index == CurveKey.parse("USD.SOFR.1D")
    assert swap.floating_leg.coupon.rate_kind is RateKind.Compounded


def test_family_and_tenor_resolve_like_a_full_key():
    swap = FixedFloatSwap(notional=1e6, currency="USD", rate_index="CME-TERM-SOFR", index_tenor="3M", **TERMS)
    assert swap == FixedFloatSwap(notional=1e6, rate_index="USD.CME-TERM-SOFR.3M", **TERMS)
    assert swap.floating_leg.observation.reset_frequency == Frequency.Quarterly
    with pytest.raises(KeyError):
        FixedFloatSwap(notional=1e6, rate_index="CME-TERM-SOFR", **TERMS)
    with pytest.raises(ValueError, match="currency"):
        FixedFloatSwap(notional=1e6, currency="EUR", rate_index="USD.SOFR.1D", **TERMS)


def test_annual_resets_cannot_silently_project_a_year_on_a_three_month_index():
    with pytest.raises(ValidationException, match="reset_frequency"):
        FixedFloatSwap(notional=1e6, rate_index="USD.CME-TERM-SOFR.3M", reset_frequency=Frequency.Annually, **TERMS)


def test_explicit_legs_require_both_types_and_cannot_mix_with_trader_terms():
    swap = OISSwap(notional=1e6, **TERMS)
    with pytest.raises(ValidationException, match="fixed_leg"):
        replace(swap, fixed_leg=None)
    with pytest.raises(ValidationException, match="floating_leg"):
        replace(swap, floating_leg="SOFR")
    with pytest.raises(TypeError):
        OISSwap(fixed_leg=swap.fixed_leg, floating_leg=swap.floating_leg, notional=-1e6)


def test_ois_checks_each_scheduled_coupon():
    term = FixedFloatSwap(notional=1e6, rate_index="USD.CME-TERM-SOFR.3M", **TERMS)
    leg = term.floating_leg
    schedule = CouponSchedule((CouponEvent(leg.effective, leg.coupon),))
    with pytest.raises(ValidationException) as exc:
        OISSwap(fixed_leg=term.fixed_leg, floating_leg=leg.replace(coupon=schedule))
    assert {issue.path for issue in exc.value.result.failures} == {
        "floating_leg.coupon.events[0].coupon.rate_index",
        "floating_leg.coupon.events[0].coupon.rate_kind",
    }


def test_calibration_uses_the_same_unit_coupon_swap():
    helper = swap_helper(rate=0.04, as_of=TERMS["as_of"], tenor="5Y", rate_index="SOFR")
    assert helper.swap == FixedFloatSwap(notional=1.0, fixed_rate=1.0, as_of=TERMS["as_of"], tenor="5Y")
    assert helper.quote.value == 0.04
    assert helper.curve == "USD.SOFR.1D"


def test_malformed_coupon_events_preserve_independent_validation_findings():
    swap = OISSwap(notional=1e6, **TERMS)
    malformed = swap.floating_leg.replace(coupon=CouponSchedule((None,)))
    with pytest.raises(ValidationException) as exc:
        replace(swap, floating_leg=malformed, fixed_leg=None)
    assert {issue.path for issue in exc.value.result.failures} >= {"fixed_leg", "floating_leg.coupon.events[0]"}


def test_tenor_basis_quotes_the_shorter_index_unless_overridden():
    terms = dict(
        receive_index="USD.CME-TERM-SOFR.1M",
        pay_index="USD.CME-TERM-SOFR.3M",
        notional=1e6,
        spread=0.001,
        as_of=TERMS["as_of"],
        tenor="2Y",
    )
    assert BasisSwap(**terms).receive_leg.coupon.spread == 0.001
    assert BasisSwap(**terms, spread_on="pay").pay_leg.coupon.spread == 0.001


def test_basis_swap_selects_an_index_even_at_zero_spread():
    terms = dict(receive_index="FEDFUND", pay_index="SOFR", notional=1e6, as_of=TERMS["as_of"], tenor="2Y")
    swap = BasisSwap(**terms, spread_on="receive")
    assert swap.receive_leg.principal is swap.pay_leg.principal
    assert BasisSwap.from_json(swap.to_json()) == swap
    with pytest.raises(ValidationException, match="indices must differ"):
        BasisSwap(**(terms | {"receive_index": "USD.SOFR.1D"}))
    with pytest.raises(ValueError, match="spread_on"):
        BasisSwap(**terms, spread_on="neither")
    with pytest.raises(ValidationException, match="floating leg"):
        replace(swap, pay_leg=OISSwap(notional=1e6, **TERMS).fixed_leg)


@pytest.mark.parametrize("spread_on", ["receive", "pay"])
def test_par_spread_zeroes_unequal_schedules_in_a_mixed_book(spread_on):
    as_of = TERMS["as_of"]
    term, sofr = "USD.CME-TERM-SOFR.3M", "USD.SOFR.1D"
    dates = np.array(["2026-06-01", "2036-06-01"], dtype="datetime64[D]")
    funding = YieldCurve.build(dates, np.array([1.0, 0.72]), key=sofr)
    projection = YieldCurve.build(dates, np.array([1.0, 0.68]), key=term)
    market = MarketContext(as_of, {sofr: funding, "USD.STDCSA": funding, term: projection})
    terms = dict(receive_index=term, pay_index=sofr, as_of=as_of, tenor="5Y", spread_on=spread_on)
    swap = BasisSwap(**terms, notional=1e6, spread=0.001)
    reverse = BasisSwap(**terms, notional=-1e6, spread=0.001)
    assert swap.receive_leg.payment_frequency is Frequency.Quarterly
    assert swap.pay_leg.payment_frequency is Frequency.Annually
    assert reverse.receive_leg == swap.pay_leg
    assert reverse.pay_leg == swap.receive_leg

    book = compile_instruments([swap, OISSwap(notional=1e6, **TERMS), reverse])
    result = book.price(market, ["par_spread"])
    par, other, reversed_par = result.get("par_spread")
    assert np.isnan(other)
    assert par == pytest.approx(reversed_par, abs=1e-14)
    assert result.instrument_pv[0] == pytest.approx(-result.instrument_pv[2], abs=1e-8)
    at_par = BasisSwap(**terms, notional=1e6, spread=par)
    assert at_par(market, ["pv"]).pv == pytest.approx(0.0, abs=1e-8)
    if has_program(Backend.Numba):
        compiled = book.price(market, ["par_spread"], backend=Backend.Numba)
        np.testing.assert_allclose(compiled.get("par_spread"), result.get("par_spread"), atol=1e-12, rtol=0)
