"""Dated coupons, lookback styles and one-period legs, followed through to the compiled grid."""

import numpy as np

from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments.leg import (
    PaymentConvention,
    CouponEvent,
    CouponSchedule,
    FixedCoupon,
    FloatingCoupon,
    Leg,
    ObservationConvention,
    Principal,
    RateKind,
)
from quant_toolkit.finance.products import FixedFloatSwap
from quant_toolkit.finance.instruments.schedules import build_leg_schedules
from quant_toolkit.finance.instruments.schedules.observation import LookbackStyle
from quant_toolkit.finance.pricing.kernels import compile_portfolio
from quant_toolkit.finance.pricing.pricers.legs import leg_spec

EFFECTIVE = Date(2026, 1, 15)
MATURITY = Date(2031, 1, 15)
SOFR = CurveKey.parse("USD.SOFR.1D")
TERM_SOFR = CurveKey.parse("USD.CME-TERM-SOFR.1M")


class TestPiecewiseCouponsReachThePricer(UnitTest):
    """A dated coupon schedule on a swap leg is what gets compiled."""

    def test_fixed_then_compounded_leg_switches_rate_kind(self):
        swap = FixedFloatSwap(
            notional=1e6, rate_index=str(SOFR), fixed_rate=0.04, tenor="5Y", as_of=Date(2026, 1, 13)
        )
        fixed = swap.receive_leg
        switch = CouponSchedule(
            (
                CouponEvent(fixed.effective, FixedCoupon(0.03)),
                CouponEvent(Date(2028, 1, 15), FloatingCoupon(SOFR, rate_kind=RateKind.Compounded)),
            )
        )
        piecewise = fixed.replace(coupon=switch, observation=swap.pay_leg.observation)
        piecewise.validate()
        ki = compile_portfolio(
            [
                leg_spec(piecewise, 1.0, "USD.STDCSA", str(piecewise.rate_index), 0),
                leg_spec(swap.pay_leg, -1.0, "USD.STDCSA", str(swap.pay_leg.rate_index), 0),
            ]
        )
        kinds = ki.rate_kind[ki.leg_offsets[0] : ki.leg_offsets[1]]
        self.assertEqual(kinds[0], RateKind.Fixed)
        self.assertEqual(kinds[-1], RateKind.Compounded)
        self.assertGreater(ki.n_obs_periods, 0)


class TestLookbackStyleReachesTheGrid(UnitTest):
    """A term-rate compounder (monthly fixings in a quarterly coupon) must read each month, not an overnight."""

    def _schedule(self, style: str | None, reset: Frequency = Frequency.Monthly):
        leg = Leg(
            effective=EFFECTIVE,
            maturity=MATURITY,
            currency="USD",
            principal=Principal(1e6),
            payment=PaymentConvention(
                payment_frequency=Frequency.Quarterly,
                day_count_method=DayCountMethod.Actual360,
            ),
            coupon=FloatingCoupon(SOFR if reset is Frequency.Daily else TERM_SOFR, rate_kind=RateKind.Compounded),
            observation=ObservationConvention(
                reset_frequency=reset, lookback_style=None if style is None else LookbackStyle[style]
            ),
        )
        leg.validate()
        return leg_spec(leg, 1.0, "USD.STDCSA", str(leg.rate_index), 0).observation_schedule

    def test_the_style_is_derived_from_the_reset_grid_when_not_given(self):
        term = self._schedule(None)  # monthly fixings: whole sub-period
        shift = self._schedule("ObservationShift")
        np.testing.assert_array_equal(term.fixing_starts, shift.fixing_starts)
        np.testing.assert_array_equal(term.fixing_ends, shift.fixing_ends)
        self.assertEqual(term.fixing_ends[0], Date(2026, 2, 15).to_numpy())
        daily = self._schedule(None, reset=Frequency.Daily)  # daily fixings: the overnight print
        lookback = self._schedule("Lookback", reset=Frequency.Daily)
        np.testing.assert_array_equal(daily.fixing_ends, lookback.fixing_ends)
        self.assertEqual((daily.fixing_ends[0] - daily.fixing_starts[0]).astype(int), 1)

    def test_observation_shift_reads_the_whole_sub_period(self):
        ps = self._schedule("ObservationShift")
        self.assertEqual(ps.weights.size, 60)  # 20 quarters x 3 months
        self.assertEqual(ps.fixing_starts[0], EFFECTIVE.to_numpy())
        self.assertEqual(ps.fixing_ends[0], Date(2026, 2, 15).to_numpy())

    def test_isda_lookback_on_a_term_grid_reads_the_whole_sub_period(self):
        ps = self._schedule("Lookback")
        self.assertEqual(ps.fixing_starts[0], EFFECTIVE.to_numpy())
        # the month's rate, not an overnight; the Sunday boundary (Feb 15) reads Friday's fixing, as ISDA Lookback rolls it
        self.assertEqual(ps.fixing_ends[0], Date(2026, 2, 13).to_numpy())
        inside = np.diff(ps.fixing_starts) > np.timedelta64(0, "D")
        np.testing.assert_array_equal(ps.fixing_ends[:-1][inside], ps.fixing_starts[1:][inside])  # windows tile

    def test_isda_lookback_on_a_daily_grid_still_reads_an_overnight(self):
        ps = self._schedule("Lookback", reset=Frequency.Daily)
        self.assertEqual((ps.fixing_ends[0] - ps.fixing_starts[0]).astype(int), 1)


class TestOnePeriodLegWithDailyFixings(UnitTest):
    """``Frequency.Once`` is the slowest frequency, so a daily reset under it is intra-period."""

    def test_once_plus_daily_reset_builds_the_full_fixing_grid(self):
        start, end = Date(2026, 9, 16), Date(2026, 12, 16)
        ps, obs = build_leg_schedules(
            start,
            end,
            Frequency.Once,
            DayCountMethod.Actual360,
            BDC.NoAdjustment,
            "no_holidays",
            reset_frequency=Frequency.Daily,
            build_observations=True,
        )
        self.assertEqual(ps.n_periods, 1)
        self.assertEqual(obs.weights.size, int(np.busday_count(start.to_numpy(), end.to_numpy())))
