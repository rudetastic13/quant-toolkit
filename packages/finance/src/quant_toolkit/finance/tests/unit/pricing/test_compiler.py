"""Compiler + reprice: columnar lowering, kind-grouping, and piecewise coupons.

Flagship cases:
- fixed-rate STEP-UP bond (pure-fixed but exercises piecewise column lowering),
- par compounded-SOFR swap -> net PV ~ 0 (fixed leg + compounded leg in one reprice),
- a piecewise fixed -> compounded -> fixed leg (arbitrary switches).
"""

from dataclasses import replace

import numpy as np

from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency, BDC
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.instruments.schedules.amortization import principal_flows
from quant_toolkit.finance.instruments.schedules.payment_schedule import build_leg_schedules, governing_index
from quant_toolkit.finance.instruments.enums import MarginTreatment, PrincipalExchange
from quant_toolkit.finance.pricing.engines.numpy.program import NumpyProgram
from quant_toolkit.finance.pricing.kernels import (
    NO_CAP,
    NO_CURVE,
    NO_FLOOR,
    CouponRow,
    CouponTerms,
    LegSpec,
    compile_portfolio,
)
from quant_toolkit.finance.pricing.types import RateKind

ACT360 = DayCountMethod.Actual360
CAL = "no_holidays"
CURVE = "USD.SOFR.1D"


def _notional(ps, amount: float = 100.0) -> np.ndarray:
    return np.full(ps.n_periods, amount)


def _fixed(rate: float) -> CouponRow:
    return CouponRow(RateKind.Fixed, fixed_rate=rate)


def _compounded(*, index_floor=NO_FLOOR, cap=NO_CAP, floor=NO_FLOOR) -> CouponRow:
    return CouponRow(RateKind.Compounded, index_floor=index_floor, cap=cap, floor=floor)


def _coupon(ps, *events: tuple[Date, CouponRow]) -> CouponTerms:
    """Resolve dated coupon rows onto the schedule's accrual periods."""
    anchors = np.array([date.to_numpy() for date, _ in events], dtype="datetime64[D]")
    return CouponTerms.from_events([row for _, row in events], governing_index(anchors, ps.accrual_starts))


def _market(origin="2026-06-01"):
    dates = np.array([origin, "2028-06-01", "2031-06-01"], dtype="datetime64[D]")
    t = (dates.astype(np.int64) - dates[0].astype(np.int64)) / 365.0
    yield_curve = YieldCurve.build(dates, np.exp(-0.04 * t), key="USD.SOFR.1D")
    return MarketContext(as_of=Date(2026, 6, 1), curves={yield_curve.name: yield_curve, "USD.STDCSA": yield_curve}), yield_curve


def _annual_schedule(years=4, build_obs=False):
    ps, obs = build_leg_schedules(
        Date(2026, 6, 1), Date(2026 + years, 6, 1), Frequency.Annually,
        ACT360, BDC.ModifiedFollowing, CAL, build_observations=build_obs, reset_frequency=Frequency.Daily,
    )
    return (ps, obs) if build_obs else ps


class TestPortfolioLayout(UnitTest):
    def test_empty_portfolio_has_typed_columns(self):
        inputs = compile_portfolio([])
        self.assertEqual((inputs.n_legs, inputs.n_flows, inputs.n_instruments, inputs.n_obs_periods), (0, 0, 0, 0))
        self.assertEqual(inputs.curve_names, [])
        self.assertEqual(inputs.obs_starts.dtype, np.dtype("datetime64[D]"))
        self.assertEqual(inputs.obs_offsets.dtype, np.intp)
        for name in CouponRow._fields:
            dtype = np.int8 if name in ("margin", "rate_kind") else np.float64
            np.testing.assert_array_equal(getattr(inputs, name), np.empty(0, dtype=dtype), strict=True)

    def test_coupon_columns_and_principal_defaults(self):
        ps = _annual_schedule(2)
        floating = CouponRow(
            RateKind.Float, spread=0.001, index_floor=0.0, cap=0.07, floor=0.02, margin=MarginTreatment.Exclusive
        )
        coupon = CouponTerms.from_events([floating, _fixed(0.03)], np.array([1, 0]))
        leg = LegSpec(ps, coupon, -1.0, "USD.STDCSA", CURVE, _notional(ps), 0, ps.payment_dates[-1:], np.array([100.0]))
        inputs = compile_portfolio([leg])
        np.testing.assert_array_equal(inputs.proj_curve, [NO_CURVE, 1, NO_CURVE])
        np.testing.assert_array_equal(inputs.is_principal, [False, False, True])
        principal = CouponRow(RateKind.Fixed, fixed_rate=1.0, index_floor=NO_FLOOR, cap=NO_CAP, floor=NO_FLOOR)
        for name in CouponRow._fields:
            with self.subTest(name=name):
                column = getattr(inputs, name)
                self.assertTrue(column.flags.c_contiguous)
                np.testing.assert_array_equal(column[:2], getattr(coupon, name), strict=True)
                self.assertEqual(column[2], getattr(principal, name))
        np.testing.assert_array_equal(inputs.index_floor, [NO_FLOOR, 0.0, NO_FLOOR])
        np.testing.assert_array_equal(inputs.cap, [NO_CAP, 0.07, NO_CAP])
        np.testing.assert_array_equal(inputs.floor, [NO_FLOOR, 0.02, NO_FLOOR])

    def test_observation_blocks_skip_fixed_rows_and_principal_across_legs(self):
        ps, obs = _annual_schedule(4, build_obs=True)
        events = [_compounded(), _fixed(0.04), CouponRow(RateKind.Averaged)]
        coupon = CouponTerms.from_events(events, np.array([0, 1, 2, 0]))
        leg = LegSpec(
            ps, coupon, 1.0, "USD.STDCSA", CURVE, _notional(ps), 0, ps.payment_dates[-1:], np.array([100.0]), obs
        )
        other = replace(
            leg, instrument=1, projection_curve="USD.FEDFUND.1D", observation_schedule=replace(obs, plain_daily=False)
        )
        inputs = compile_portfolio([leg, other])
        self.assertEqual(inputs.curve_names, ["USD.STDCSA", CURVE, "USD.FEDFUND.1D"])
        np.testing.assert_array_equal(inputs.leg_offsets, [0, 5])
        np.testing.assert_array_equal(inputs.obs_flow, [0, 2, 3, 5, 7, 8])
        np.testing.assert_array_equal(inputs.obs_proj_curve, [1, 1, 1, 2, 2, 2])
        np.testing.assert_array_equal(inputs.obs_plain_daily, [True, True, True, False, False, False])
        keep = (obs.interest_starts < ps.accrual_starts[1]) | (obs.interest_starts >= ps.accrual_starts[2])
        starts = obs.interest_starts[keep]
        offsets = np.searchsorted(starts, ps.accrual_starts[[0, 2, 3]])
        np.testing.assert_array_equal(inputs.obs_offsets, np.r_[offsets, offsets + starts.size])
        np.testing.assert_array_equal(inputs.obs_starts, np.tile(obs.fixing_starts[keep], 2))
        np.testing.assert_array_equal(inputs.obs_ends, np.tile(obs.fixing_ends[keep], 2))
        np.testing.assert_array_equal(inputs.obs_w, np.tile(obs.weights[keep], 2))

    def test_instrument_count_uses_highest_index_in_any_leg(self):
        ps = _annual_schedule(2)
        coupon = _coupon(ps, (Date(2026, 6, 1), _fixed(0.03)))
        leg = LegSpec(ps, coupon, 1.0, CURVE, None, _notional(ps))
        inputs = compile_portfolio([replace(leg, instrument=i) for i in (0, 2, 2, 1)])
        self.assertEqual(inputs.n_instruments, 3)
        np.testing.assert_array_equal(inputs.leg_instrument, [0, 2, 2, 1])
        np.testing.assert_array_equal(inputs.leg_offsets, [0, 2, 4, 6])

    def test_observation_requirements_are_checked_per_leg(self):
        ps, obs = _annual_schedule(2, build_obs=True)
        coupon = _coupon(ps, (Date(2026, 6, 1), _compounded()))
        leg = LegSpec(ps, coupon, 1.0, CURVE, CURVE, _notional(ps), observation_schedule=obs)
        with self.assertRaisesRegex(ValueError, "require an observation schedule"):
            compile_portfolio([leg, replace(leg, observation_schedule=None)])
        single = _coupon(ps, (Date(2026, 6, 1), CouponRow(RateKind.Float)))
        with self.assertRaisesRegex(ValueError, "one observation per accrual period"):
            compile_portfolio([leg, replace(leg, coupon=single)])

    def test_mismatched_columns_cannot_broadcast(self):
        ps = _annual_schedule(2)
        coupon = _coupon(ps, (Date(2026, 6, 1), _fixed(0.03)))
        leg = LegSpec(ps, coupon, 1.0, CURVE, None, _notional(ps))
        with self.assertRaisesRegex(ValueError, "coupon cap"):
            compile_portfolio([replace(leg, coupon=replace(coupon, cap=np.array([0.03])))])
        with self.assertRaisesRegex(ValueError, "principal dates and amounts"):
            compile_portfolio([replace(leg, principal_amounts=np.array([100.0]))])


class TestFixedStepUpBond(UnitTest):

    def test_step_up_rates_lowered_per_period(self):
        # 3% for y1-2, 4% y3, 5% y4 — a step-up encoded as 3 events on one leg
        ps = _annual_schedule(4)
        coupon = _coupon(
            ps,
            (Date(2026, 6, 1), _fixed(0.03)),
            (Date(2028, 6, 1), _fixed(0.04)),
            (Date(2029, 6, 1), _fixed(0.05)),
        )
        leg = LegSpec(ps, coupon, sign=1.0, discount_curve=CURVE, projection_curve=None,
                      notional=_notional(ps), instrument=0)
        ki = compile_portfolio([leg])
        # all fixed, but the fixed_rate column steps up
        self.assertTrue(np.all(ki.rate_kind == RateKind.Fixed))
        np.testing.assert_array_equal(ki.fixed_rate, [0.03, 0.03, 0.04, 0.05])

    def test_step_up_pv_equals_manual(self):
        mkt, curve = _market()
        ps = _annual_schedule(4)
        rates = [0.03, 0.03, 0.04, 0.05]
        coupon = _coupon(
            ps,
            (Date(2026, 6, 1), _fixed(0.03)),
            (Date(2028, 6, 1), _fixed(0.04)),
            (Date(2029, 6, 1), _fixed(0.05)),
        )
        leg = LegSpec(ps, coupon, 1.0, CURVE, None, _notional(ps), 0)
        res = NumpyProgram(compile_portfolio([leg])).reprice(mkt)

        df = curve.discount_factor(ps.payment_dates)
        manual = float(np.sum(100.0 * np.array(rates) * ps.period_fracs * df))
        self.assertAlmostEqual(res.instrument_pv[0], manual, places=10)


class TestParCompoundedSwap(UnitTest):

    def test_par_swap_pv_zero(self):
        mkt, curve = _market()
        fixed_ps = _annual_schedule(4)
        float_ps, obs = _annual_schedule(4, build_obs=True)

        # par rate from the curve
        df_end = curve.discount_factor(fixed_ps.accrual_ends)
        annuity = float(np.sum(fixed_ps.period_fracs * df_end))
        par = (1.0 - float(df_end[-1])) / annuity

        fixed_leg = LegSpec(
            fixed_ps,
            _coupon(fixed_ps, (Date(2026, 6, 1), _fixed(par))),
            sign=1.0, discount_curve=CURVE, projection_curve=None,
            notional=_notional(fixed_ps), instrument=0,
        )
        float_leg = LegSpec(
            float_ps,
            _coupon(float_ps, (Date(2026, 6, 1), _compounded())),
            sign=-1.0, discount_curve=CURVE, projection_curve=CURVE,
            notional=_notional(float_ps), instrument=0, observation_schedule=obs,
        )
        res = NumpyProgram(compile_portfolio([fixed_leg, float_leg])).reprice(mkt)
        # two legs, one instrument -> net PV ~ 0
        self.assertEqual(res.leg_pv.shape[0], 2)
        self.assertEqual(res.instrument_pv.shape[0], 1)
        self.assertAlmostEqual(float(res.instrument_pv[0]), 0.0, places=8)

    def test_two_swaps_population(self):
        # two independent swaps in one compiled portfolio -> two instrument PVs
        mkt, curve = _market()
        fixed_ps = _annual_schedule(4)
        float_ps, obs = _annual_schedule(4, build_obs=True)
        df_end = curve.discount_factor(fixed_ps.accrual_ends)
        par = (1.0 - float(df_end[-1])) / float(np.sum(fixed_ps.period_fracs * df_end))

        legs = []
        for inst in (0, 1):
            legs.append(LegSpec(fixed_ps, _coupon(fixed_ps, (Date(2026, 6, 1), _fixed(par))),
                                1.0, CURVE, None, _notional(fixed_ps), inst))
            legs.append(LegSpec(float_ps, _coupon(float_ps, (Date(2026, 6, 1), _compounded())),
                                -1.0, CURVE, CURVE, _notional(float_ps), inst, observation_schedule=obs))
        res = NumpyProgram(compile_portfolio(legs)).reprice(mkt)
        self.assertEqual(res.instrument_pv.shape[0], 2)
        np.testing.assert_allclose(res.instrument_pv, 0.0, atol=1e-8)


class TestPiecewiseSwitches(UnitTest):

    def test_fixed_compounded_fixed(self):
        # one leg: y1 fixed, y2-3 compounded SOFR, y4 fixed — arbitrary switches
        mkt, _ = _market()
        ps, obs = _annual_schedule(4, build_obs=True)
        coupon = _coupon(
            ps,
            (Date(2026, 6, 1), _fixed(0.035)),
            (Date(2027, 6, 1), _compounded()),
            (Date(2029, 6, 1), _fixed(0.05)),
        )
        leg = LegSpec(ps, coupon, 1.0, CURVE, CURVE, _notional(ps), 0, observation_schedule=obs)
        ki = compile_portfolio([leg])
        np.testing.assert_array_equal(
            ki.rate_kind,
            [RateKind.Fixed, RateKind.Compounded, RateKind.Compounded, RateKind.Fixed],
        )
        # only the two compounded periods contribute to the global obs grid
        self.assertEqual(ki.n_obs_periods, 2)

        res = NumpyProgram(ki).reprice(mkt)
        # fixed periods carry their stepped rates; compounded periods are positive & sensible
        self.assertAlmostEqual(res.rate[0], 0.035, places=12)
        self.assertAlmostEqual(res.rate[3], 0.05, places=12)
        self.assertTrue(np.all(res.rate[1:3] > 0))
        self.assertTrue(np.isfinite(res.instrument_pv[0]))


class TestOptionalBounds(UnitTest):
    """A genuine 0% bound must be distinguishable from 'no bound' in the lowered columns."""


    def _compile_with(self, *, index_floor, cap, floor):
        ps, obs = _annual_schedule(2, build_obs=True)
        row = _compounded(index_floor=index_floor, cap=cap, floor=floor)
        leg = LegSpec(ps, _coupon(ps, (Date(2026, 6, 1), row)), 1.0, CURVE, CURVE, _notional(ps), 0, observation_schedule=obs)
        return compile_portfolio([leg])

    def test_sentinels_pass_through(self):
        ki = self._compile_with(index_floor=NO_FLOOR, cap=NO_CAP, floor=NO_FLOOR)
        self.assertTrue(np.all(ki.index_floor == NO_FLOOR))
        self.assertTrue(np.all(ki.cap == NO_CAP))
        self.assertTrue(np.all(ki.floor == NO_FLOOR))

    def test_explicit_zero_is_preserved(self):
        # 0% floor (SOFR floored at 0) must survive as 0.0, NOT collapse to "no bound"
        ki = self._compile_with(index_floor=0.0, cap=0.0, floor=0.0)
        self.assertTrue(np.all(ki.index_floor == 0.0))
        self.assertTrue(np.all(ki.cap == 0.0))
        self.assertTrue(np.all(ki.floor == 0.0))


class TestPrincipalLowering(UnitTest):
    """Principal flows come from the per-period notional: a bullet repays once, an amortiser as it goes."""


    def _leg(self, notional, exchange):
        ps = _annual_schedule(4)
        coupon = _coupon(ps, (Date(2026, 6, 1), _fixed(0.03)))
        dates, amounts = principal_flows(ps, notional, exchange)
        return ps, LegSpec(ps, coupon, 1.0, CURVE, None, notional, 0, dates, amounts)

    def test_bullet_repays_at_maturity_only(self):
        ps, leg = self._leg(_notional(ps=_annual_schedule(4)), PrincipalExchange.Both)
        ki = compile_portfolio([leg])
        self.assertEqual(ki.n_flows, 4 + 2)
        np.testing.assert_array_equal(ki.notional[4:], [-100.0, 100.0])
        self.assertEqual(ki.pay_dates[4], ps.accrual_starts[0])
        self.assertEqual(ki.pay_dates[5], ps.payment_dates[-1])
        np.testing.assert_array_equal(ki.period_frac[4:], [1.0, 1.0])
        np.testing.assert_array_equal(ki.fixed_rate[4:], [1.0, 1.0])

    def test_amortiser_pays_each_step_down_on_its_payment_date(self):
        ps, leg = self._leg(np.array([100.0, 75.0, 50.0, 25.0]), PrincipalExchange.Both)
        ki = compile_portfolio([leg])
        np.testing.assert_array_equal(ki.notional[:4], [100.0, 75.0, 50.0, 25.0])  # coupons accrue on the outstanding
        self.assertEqual(ki.n_flows, 4 + 1 + 4)
        np.testing.assert_array_equal(ki.notional[4:], [-100.0, 25.0, 25.0, 25.0, 25.0])
        np.testing.assert_array_equal(ki.pay_dates[5:], ps.payment_dates)
        self.assertEqual(ki.notional[4:].sum(), 0.0)  # what went out comes back

    def test_principal_only_on_the_slower_grid_skips_flat_periods(self):
        # principal every second coupon period: the notional is flat in between, so no flow there
        ps, leg = self._leg(np.array([100.0, 100.0, 50.0, 50.0]), PrincipalExchange.Final)
        ki = compile_portfolio([leg])
        self.assertEqual(ki.n_flows, 4 + 2)
        np.testing.assert_array_equal(ki.notional[4:], [50.0, 50.0])
        np.testing.assert_array_equal(ki.pay_dates[4:], ps.payment_dates[[1, 3]])

    def test_amortising_pv_is_the_sum_of_its_flows(self):
        mkt, _ = _market()
        ps, leg = self._leg(np.array([100.0, 75.0, 50.0, 25.0]), PrincipalExchange.Both)
        res = NumpyProgram(compile_portfolio([leg])).reprice(mkt)
        self.assertAlmostEqual(res.instrument_pv[0], res.flow_pv.sum(), places=9)
        bullet = NumpyProgram(compile_portfolio([self._leg(_notional(ps), PrincipalExchange.Both)[1]])).reprice(mkt)
        self.assertLess(abs(res.instrument_pv[0]), abs(bullet.instrument_pv[0]))  # less duration, closer to par

    def test_notional_must_be_one_value_per_period(self):
        ps = _annual_schedule(4)
        coupon = _coupon(ps, (Date(2026, 6, 1), _fixed(0.03)))
        with self.assertRaises(ValueError):
            compile_portfolio([LegSpec(ps, coupon, 1.0, CURVE, None, np.array([100.0, 50.0]), 0)])

    def test_coupon_terms_must_be_one_value_per_period(self):
        ps = _annual_schedule(4)
        coupon = _coupon(_annual_schedule(2), (Date(2026, 6, 1), _fixed(0.03)))
        with self.assertRaises(ValueError):
            compile_portfolio([LegSpec(ps, coupon, 1.0, CURVE, None, _notional(ps), 0)])
