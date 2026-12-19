"""European swaptions in ``products.iro``: parity with the retiring swaption, then the product's own rules."""

import numpy as np

from quant_toolkit.common.object import ValidationException
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date, Term
from quant_toolkit.finance.instruments.enums import InstrumentValidationType
from quant_toolkit.finance.instruments.leg import CouponEvent, CouponSchedule, FixedCoupon
from quant_toolkit.finance.instruments.resolution import Swaption as LegacySwaption
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.markets.vols import FlatVolSurface, ModelVolCube, VolNamespace, VolUnits
from quant_toolkit.finance.pricing.pricers import SwaptionPricer
from quant_toolkit.finance.products import FixedFloatSwap, Swaption

AS_OF = Date(2026, 6, 1)
SOFR = "USD.SOFR.1D"
LOGNORMAL = "USD.SOFR.LN"


def _market() -> MarketContext:
    origin = AS_OF.to_numpy()
    dates = np.array([origin + np.timedelta64(d, "D") for d in (0, 365, 3 * 365, 7 * 365, 12 * 365)])
    t = (dates.astype(np.int64) - dates[0].astype(np.int64)) / 365.0
    sofr = YieldCurve.build(dates, np.exp(-np.array([0.0, 0.035, 0.04, 0.045, 0.047]) * t), key=SOFR)
    vols = VolNamespace()
    vols.bind(SOFR, ModelVolCube(FlatVolSurface(0.01), VolUnits.Normal))
    vols.bind(LOGNORMAL, ModelVolCube(FlatVolSurface(0.25), VolUnits.Lognormal))
    return MarketContext(AS_OF, {SOFR: sofr, "USD.STDCSA": sofr}, vols=vols)


TERMS = [
    dict(notional=1e6, strike=0.04, expiry="1Y", swap_tenor="5Y", payer=True),
    dict(notional=2e6, strike=0.045, expiry="2Y", swap_tenor="10Y", payer=False),
    dict(notional=5e5, strike=0.042, expiry="6M", swap_tenor="3Y", payer=True, position=-3.0),
    dict(notional=1e6, strike=0.04, expiry="1Y", swap_tenor="5Y", payer=False, vol_name=LOGNORMAL),
]


class TestParityWithTheRetiringSwaption(UnitTest):
    def test_same_prices_greeks_and_risk(self):
        market = _market()
        old = SwaptionPricer().compile([LegacySwaption.european(as_of=AS_OF, **terms) for terms in TERMS])
        new = SwaptionPricer().compile([Swaption.european(as_of=AS_OF, **terms) for terms in TERMS])
        a, e = new.price(market), old.price(market)
        for measure in ("pv", "forward", "annuity", "volatility"):
            np.testing.assert_array_equal(getattr(a, measure), getattr(e, measure), err_msg=measure)
        for greek in ("delta", "vega", "gamma"):
            np.testing.assert_array_equal(getattr(a.greeks, greek), getattr(e.greeks, greek), err_msg=greek)
        ra, re = new.risk(market, SOFR), old.risk(market, SOFR)
        np.testing.assert_array_equal(ra.curve_gradient, re.curve_gradient)
        np.testing.assert_array_equal(ra.dv01, re.dv01)
        self.assertEqual(ra.vol_gradient.keys(), re.vol_gradient.keys())
        for name in re.vol_gradient:
            np.testing.assert_array_equal(ra.vol_gradient[name], re.vol_gradient[name], err_msg=name)


class TestSwaption(UnitTest):
    def _option(self, payer=True) -> Swaption:
        return Swaption.european(notional=1e6, strike=0.04, expiry="1Y", swap_tenor="5Y", as_of=AS_OF, payer=payer)

    def test_direction_and_strike_come_from_the_underlying(self):
        payer, receiver = self._option(True), self._option(False)
        self.assertTrue(payer.payer and payer.underlying.payer)
        self.assertFalse(receiver.payer)
        self.assertEqual((payer.strike, receiver.strike), (0.04, 0.04))
        self.assertIsInstance(payer.underlying, FixedFloatSwap)

    def test_equal_dated_rates_are_one_strike_and_a_step_up_is_rejected(self):
        market = _market()
        option = self._option()
        fixed = option.underlying.fixed_leg
        start, step = fixed.effective, fixed.effective + Term.from_str("2Y")

        def with_coupon(second: float) -> FixedFloatSwap:
            coupon = CouponSchedule((CouponEvent(start, FixedCoupon(0.04)), CouponEvent(step, FixedCoupon(second))))
            return option.underlying.replace(fixed_leg=fixed.replace(coupon=coupon))

        equal = Swaption(underlying=with_coupon(0.04), expiry=option.expiry)
        np.testing.assert_array_equal(
            SwaptionPricer().price([equal], market).pv, SwaptionPricer().price([option], market).pv
        )
        with self.assertRaises(ValidationException) as raised:
            Swaption(underlying=with_coupon(0.05), expiry=option.expiry)
        pairing = raised.exception.result.by_category(InstrumentValidationType.InvalidPairing)
        self.assertEqual([issue.path for issue in pairing], ["underlying.fixed_leg.coupon"])

    def test_documents_round_trip(self):
        option = self._option(False)
        self.assertEqual(Swaption.from_json(option.to_json()), option)
