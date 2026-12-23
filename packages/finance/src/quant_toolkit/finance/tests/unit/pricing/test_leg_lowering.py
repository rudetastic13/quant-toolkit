"""Lowering composed legs to LegSpec: every leg shape, curve resolution, principal flows and grid checks.

Products validate their legs; lowering assumes valid terms. Dated coupon and balance events
must start a generated accrual period, and their anchors roll with the accrual boundaries.
Product-level parity with the retired CommonInstrument path was established when products
moved onto Leg (leg migration stage 3).
"""

from dataclasses import dataclass, replace
from importlib.util import find_spec


import numpy as np

from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.dates.enums import FixingType
from quant_toolkit.finance.instruments.enums import AmortizationType, MarginTreatment, PrincipalExchange
from quant_toolkit.finance.instruments.leg import (
    PaymentConvention,
    Amortization,
    CouponEvent,
    CouponSchedule,
    FixedCoupon,
    FloatingCoupon,
    Leg,
    NotionalEvent,
    NotionalSchedule,
    ObservationConvention,
    Principal,
    RateKind,
)
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.pricing.kernels import KernelInputs, compile_portfolio
from quant_toolkit.finance.pricing.pricers import LegPricer
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.pricers.legs import leg_spec, projection_curve_name
from quant_toolkit.finance.pricing.types import Backend

START = Date(2026, 1, 15)
STEP = Date(2028, 1, 15)  # a Saturday
END = Date(2030, 1, 15)
SOFR = CurveKey.projection("USD", "SOFR")
TERM_SOFR = CurveKey.parse("USD.CME-TERM-SOFR.3M")
FUNDING = "USD.STDCSA"
DEFAULT_PROJECTION = "USD.DEFAULT.1D"
TERMS = dict(
    effective=START,
    maturity=END,
    currency="USD",
    payment=PaymentConvention(
        payment_frequency=Frequency.Quarterly,
        day_count_method=DayCountMethod.Actual360,
        bdc_accrual=BDC.ModifiedFollowing,
    ),
)
DAILY = ObservationConvention(reset_frequency=Frequency.Daily, lookback=Term.from_str("2BD"))


def _shapes() -> dict[str, Leg]:
    """Leg shapes the current products and tests exercise, plus each coupon and balance variant."""
    fixed = Leg(**TERMS, principal=Principal(1e6), coupon=FixedCoupon(0.04))
    compounded = FloatingCoupon(SOFR, rate_kind=RateKind.Compounded, spread=0.001, floor=0.0, cap=0.08)
    step_up = CouponSchedule((CouponEvent(START, FixedCoupon(0.04)), CouponEvent(STEP, FixedCoupon(0.05))))
    return {
        "fixed bullet": fixed,
        "fixed with stubs and delay": fixed.replace(
            first_regular_accrual_date=Date(2026, 3, 15),
            payment=replace(TERMS["payment"], payment_delay=Term.from_str("2BD")),
        ),
        "compounded SOFR": fixed.replace(coupon=compounded, observation=DAILY),
        "compounded exclusive margin": fixed.replace(
            coupon=FloatingCoupon(
                SOFR, rate_kind=RateKind.Compounded, spread=0.002, margin_treatment=MarginTreatment.Exclusive
            ),
            observation=ObservationConvention(reset_frequency=Frequency.Daily, lockout=Term.from_str("2BD")),
        ),
        "averaged SOFR": fixed.replace(
            coupon=FloatingCoupon(SOFR, rate_kind=RateKind.Averaged, index_floor=0.0),
            observation=ObservationConvention(reset_frequency=Frequency.Daily),
        ),
        "term float": fixed.replace(coupon=FloatingCoupon(TERM_SOFR, spread=0.0015)),
        "term float in advance, slower reset": fixed.replace(
            payment=replace(TERMS["payment"], payment_frequency=Frequency.Monthly),
            coupon=FloatingCoupon(TERM_SOFR),
            observation=ObservationConvention(reset_frequency=Frequency.Quarterly, fixing_type=FixingType.Advance),
        ),
        "fixed step-up": fixed.replace(coupon=step_up),
        "fixed to compounded to fixed": fixed.replace(
            coupon=CouponSchedule(
                (
                    CouponEvent(START, FixedCoupon(0.035)),
                    CouponEvent(Date(2027, 1, 15), compounded),
                    CouponEvent(Date(2029, 1, 15), FixedCoupon(0.05)),
                )
            ),
            observation=DAILY,
        ),
        "dated balances, both exchanges": fixed.replace(
            principal=Principal(
                1e6,
                amortization=NotionalSchedule((NotionalEvent(Date(2027, 1, 15), 600_000),)),
                exchange=PrincipalExchange.Both,
            )
        ),
        "straight line, annual principal": fixed.replace(
            principal=Principal(
                1e6,
                amortization=Amortization(AmortizationType.StraightLine, frequency=Frequency.Annually),
                exchange=PrincipalExchange.Final,
            )
        ),
        "level pay, interest only and balloon": fixed.replace(
            principal=Principal(
                1e6,
                amortization=Amortization(AmortizationType.LevelPay, start=Date(2027, 1, 15), term=Term.from_str("8Y")),
                exchange=PrincipalExchange.Final,
            )
        ),
        "level pay on a step-up": fixed.replace(
            coupon=step_up,
            principal=Principal(1e6, amortization=Amortization(AmortizationType.LevelPay)),
        ),
        "straight-line floater, initial exchange": fixed.replace(
            coupon=compounded,
            observation=DAILY,
            principal=Principal(
                1e6,
                amortization=Amortization(AmortizationType.StraightLine, end=Date(2029, 1, 15)),
                exchange=PrincipalExchange.Initial,
            ),
        ),
    }


def _direct(*legs: Leg) -> KernelInputs:
    for leg in legs:
        leg.validate()
    return compile_portfolio(
        [
            leg_spec(leg, (-1.0) ** i, FUNDING, projection_curve_name(leg, DEFAULT_PROJECTION), i)
            for i, leg in enumerate(legs)
        ]
    )


def _market() -> MarketContext:
    # The origin precedes the first in-advance fixing, so every flow is projected.
    dates = np.array(["2025-06-02", "2028-01-02", "2031-01-02"], dtype="datetime64[D]")
    t = (dates - dates[0]).astype(np.float64) / 365.0
    sofr = YieldCurve.build(dates, np.exp(-0.03 * t), key=str(SOFR))
    term = YieldCurve.build(dates, np.exp(-0.032 * t), key=str(TERM_SOFR))
    return MarketContext(Date(2025, 6, 2), {str(SOFR): sofr, str(TERM_SOFR): term, FUNDING: sofr})


@dataclass(frozen=True)
class _LegBook:
    """Minimal LegInstrument holding arbitrary composed legs."""

    legs: tuple[tuple[Leg, float], ...]
    currency: str = "USD"
    funding_id: str = "STDCSA"


class TestLoweringEveryShape(UnitTest):
    def test_each_shape_lowers_one_row_per_period_plus_principal(self):
        for name, leg in _shapes().items():
            with self.subTest(shape=name):
                spec = leg_spec(leg, 1.0, FUNDING, projection_curve_name(leg, DEFAULT_PROJECTION), 0)
                ki = compile_portfolio([spec])
                self.assertEqual(ki.n_flows, spec.schedule.n_periods + spec.principal_amounts.size)
                self.assertEqual(int(ki.is_principal.sum()), spec.principal_amounts.size)

    def test_portfolio_prices_consistently_across_backends(self):
        program = PricingProgram(_direct(*_shapes().values()))
        market = _market()
        reference = program.reprice(market, backend=Backend.Numpy)
        self.assertTrue(np.all(np.isfinite(reference.instrument_pv)))
        if find_spec("numba"):
            result = program.reprice(market, backend=Backend.Numba)
            # Allow sub-cent rounding from different reductions of daily compound factors.
            np.testing.assert_allclose(result.flow_pv, reference.flow_pv, rtol=1e-11, atol=1e-7)
            np.testing.assert_allclose(result.instrument_pv, reference.instrument_pv, rtol=1e-11, atol=1e-7)
            self.assertTrue(np.all(np.isfinite(program.pillar_gradient(market).values)))

    def test_cashflow_report_isolation_through_the_leg_pricer(self):
        shapes = _shapes()
        book = _LegBook(((shapes["dated balances, both exchanges"], 1.0), (shapes["compounded SOFR"], -1.0)))
        program = LegPricer().compile([book])
        market = _market()
        columns = ("pay_dates", "notional", "period_frac", "sign", "is_principal", "fixed_rate")
        original = {name: getattr(program.inputs, name).copy() for name in columns}
        first = program.price(market, ["pv", "cashflows"])
        report = first.cashflows
        report.pay_dates[0] += np.timedelta64(1, "D")
        report.notional[0] = 0.0
        report.sign[0] *= -1
        second = program.price(market, ["pv"])
        np.testing.assert_array_equal(second.instrument_pv, first.instrument_pv)
        for name, expected in original.items():
            np.testing.assert_array_equal(getattr(program.inputs, name), expected, err_msg=name)

    def test_columns_have_the_kernel_dtypes(self):
        """Columns are typed at the source; the compiler concatenates without casting."""
        day, f64 = np.dtype("datetime64[D]"), np.dtype(np.float64)
        expected = dict(
            pay_dates=day,
            period_frac=f64,
            sign=f64,
            notional=f64,
            rate_kind=np.int8,
            fixed_rate=f64,
            spread=f64,
            index_floor=f64,
            cap=f64,
            floor=f64,
            margin=np.int8,
            discount_curve=np.int64,
            proj_curve=np.int64,
            reset_starts=day,
            reset_ends=day,
            is_principal=np.bool_,
            obs_starts=day,
            obs_ends=day,
            obs_w=f64,
        )
        for inputs in (_direct(*_shapes().values()), compile_portfolio([])):
            for name, dtype in expected.items():
                with self.subTest(column=name, n_flows=inputs.n_flows):
                    self.assertEqual(getattr(inputs, name).dtype, np.dtype(dtype))

    def test_leg_pricer_signs_and_projects_each_leg(self):
        shapes = _shapes()
        receive, pay = shapes["fixed step-up"], shapes["term float"]
        ki = LegPricer().compile([_LegBook(((receive, 1.0), (pay, -1.0)))]).inputs
        legs = np.split(np.arange(ki.n_flows), ki.leg_offsets[1:])
        np.testing.assert_array_equal(ki.sign[legs[0]], 1.0)
        np.testing.assert_array_equal(ki.sign[legs[1]], -1.0)
        self.assertEqual(ki.curve_names, [FUNDING, str(TERM_SOFR)])
        np.testing.assert_array_equal(ki.proj_curve[legs[0]], -1)  # a fixed leg projects nothing
        np.testing.assert_array_equal(ki.proj_curve[legs[1]], 1)


class TestDirectLoweringResolution(UnitTest):
    def test_eager_offsets_use_interest_dates_and_survive_lockout(self):
        shapes = _shapes()
        fixed = leg_spec(shapes["fixed bullet"], 1.0, FUNDING, None, 0)
        self.assertIsNone(fixed.observation_schedule)
        self.assertIsNone(fixed.observation_offsets)
        for name in ("term float", "compounded SOFR", "compounded exclusive margin"):
            with self.subTest(name=name):
                leg = shapes[name]
                spec = leg_spec(leg, 1.0, FUNDING, projection_curve_name(leg), 0)
                offsets = spec.observation_offsets
                starts = spec.payment_schedule.accrual_starts
                obs = spec.observation_schedule
                self.assertEqual(offsets.dtype, np.dtype(np.intp))
                np.testing.assert_array_equal(obs.interest_starts[offsets], starts)
                if name == "term float":
                    np.testing.assert_array_equal(offsets, np.arange(len(starts)))
                else:
                    # An independent count of the business days preceding each period.
                    np.testing.assert_array_equal(offsets, np.busday_count(starts[0], starts))
                    np.testing.assert_array_equal(compile_portfolio([spec]).obs_offsets, offsets)
                    self.assertIs(spec.observation_offsets, offsets)

    def test_single_fixing_rejects_intra_period_observations(self):
        shapes = _shapes()
        term = leg_spec(shapes["term float"], 1.0, FUNDING, str(TERM_SOFR), 0)
        daily = leg_spec(shapes["compounded SOFR"], 1.0, FUNDING, str(SOFR), 0)
        with self.assertRaisesRegex(ValueError, "one observation per accrual period"):
            compile_portfolio([replace(term, observation_schedule=daily.observation_schedule)])

    def test_compounded_leg_requires_observations(self):
        leg = _shapes()["compounded SOFR"]
        spec = leg_spec(leg, 1.0, FUNDING, projection_curve_name(leg), 0)
        with self.assertRaisesRegex(ValueError, "observation schedule"):
            compile_portfolio([replace(spec, observation_schedule=None)])

    def test_fixed_leg_has_no_projection_and_floating_leg_uses_its_own_key(self):
        shapes = _shapes()
        fixed = leg_spec(shapes["fixed bullet"], 1.0, FUNDING, DEFAULT_PROJECTION, 0)
        self.assertIsNone(fixed.projection_curve)
        floating = shapes["term float"]
        self.assertEqual(projection_curve_name(floating, DEFAULT_PROJECTION), str(TERM_SOFR))
        self.assertEqual(projection_curve_name(shapes["fixed bullet"], DEFAULT_PROJECTION), DEFAULT_PROJECTION)
        mixed = leg_spec(shapes["fixed to compounded to fixed"], 1.0, FUNDING, str(SOFR), 0)
        self.assertEqual(mixed.projection_curve, str(SOFR))
        np.testing.assert_array_equal(np.unique(mixed.coupon.rate_kind), [RateKind.Fixed, RateKind.Compounded])

    def test_principal_flows_follow_the_exchange_instruction(self):
        # Quarterly, 600k from the fifth period: repay 400k then 600k at maturity.
        leg = _shapes()["dated balances, both exchanges"]
        spec = leg_spec(leg, 1.0, FUNDING, DEFAULT_PROJECTION, 0)
        np.testing.assert_array_equal(spec.notional[3:5], [1e6, 600_000])
        np.testing.assert_array_equal(spec.principal_amounts, [-1e6, 400_000, 600_000])
        self.assertEqual(spec.principal_dates[0], spec.schedule.accrual_starts[0])
        np.testing.assert_array_equal(spec.principal_dates[1:], spec.schedule.payment_dates[[3, -1]])
        for exchange, count in ((PrincipalExchange.Unused, 0), (PrincipalExchange.Initial, 1)):
            changed = leg.replace(principal=Principal(1e6, amortization=leg.principal.amortization, exchange=exchange))
            self.assertEqual(leg_spec(changed, 1.0, FUNDING, DEFAULT_PROJECTION, 0).principal_amounts.size, count)

    def test_rate_kind_codes_and_bounds_reach_the_columns(self):
        spec = leg_spec(_shapes()["compounded exclusive margin"], 1.0, FUNDING, str(SOFR), 0)
        self.assertTrue(np.all(spec.coupon.rate_kind == RateKind.Compounded))
        self.assertTrue(np.all(spec.coupon.margin == MarginTreatment.Exclusive))
        np.testing.assert_array_equal(spec.coupon.spread, 0.002)
        bounded = leg_spec(_shapes()["compounded SOFR"], 1.0, FUNDING, str(SOFR), 0)
        np.testing.assert_array_equal(bounded.coupon.floor, 0.0)  # a 0% floor is a bound, not "none"
        np.testing.assert_array_equal(bounded.coupon.cap, 0.08)


class TestDirectLoweringGridChecks(UnitTest):
    def test_coupon_event_inside_a_period_is_rejected(self):
        leg = _shapes()["fixed bullet"].replace(
            coupon=CouponSchedule(
                (CouponEvent(START, FixedCoupon(0.04)), CouponEvent(Date(2027, 2, 15), FixedCoupon(0.05)))
            )
        )
        leg.validate()  # contractually valid; only the generated grid shows the misalignment
        with self.assertRaises(ValueError):
            leg_spec(leg, 1.0, FUNDING, DEFAULT_PROJECTION, 0)

    def test_balance_event_inside_a_period_is_rejected(self):
        leg = _shapes()["fixed bullet"].replace(
            principal=Principal(1e6, amortization=NotionalSchedule((NotionalEvent(Date(2027, 2, 15), 5e5),)))
        )
        with self.assertRaises(ValueError):
            leg_spec(leg, 1.0, FUNDING, DEFAULT_PROJECTION, 0)

    def test_event_before_the_first_period_governs_it(self):
        leg = _shapes()["fixed bullet"].replace(
            coupon=CouponSchedule(
                (CouponEvent(Date(2025, 1, 15), FixedCoupon(0.03)), CouponEvent(STEP, FixedCoupon(0.05)))
            )
        )
        spec = leg_spec(leg, 1.0, FUNDING, DEFAULT_PROJECTION, 0)
        self.assertEqual(spec.coupon.fixed_rate[0], 0.03)

    def test_anchor_on_a_weekend_roll_date_rolls_with_the_boundary(self):
        # STEP is a Saturday. Following conventions start that period on Monday, Preceding on
        # Friday. The event governs from that period either way. (The retired CommonInstrument
        # path compared the raw anchor and, under Preceding, started the step one period late.)
        coupon = CouponSchedule((CouponEvent(START, FixedCoupon(0.04)), CouponEvent(STEP, FixedCoupon(0.05))))
        annual = replace(TERMS["payment"], payment_frequency=Frequency.Annually)
        for bdc in (BDC.ModifiedFollowing, BDC.Preceding):
            with self.subTest(bdc=bdc.name):
                leg = _shapes()["fixed bullet"].replace(payment=replace(annual, bdc_accrual=bdc), coupon=coupon)
                np.testing.assert_array_equal(_direct(leg).fixed_rate, [0.04, 0.04, 0.05, 0.05])

    def test_generated_principal_dates_must_fall_on_the_coupon_grid(self):
        leg = _shapes()["fixed bullet"].replace(
            payment=replace(TERMS["payment"], payment_frequency=Frequency.Annually),
            principal=Principal(1e6, amortization=Amortization(AmortizationType.StraightLine, start=Date(2026, 7, 15))),
        )
        with self.assertRaises(ValueError):
            leg_spec(leg, 1.0, FUNDING, DEFAULT_PROJECTION, 0)

    def test_level_pay_on_a_floating_leg_is_not_supported(self):
        leg = _shapes()["compounded SOFR"].replace(
            principal=Principal(1e6, amortization=Amortization(AmortizationType.LevelPay))
        )
        with self.assertRaises(NotImplementedError):
            leg_spec(leg, 1.0, FUNDING, str(SOFR), 0)
