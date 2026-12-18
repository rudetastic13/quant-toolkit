"""Direct lowering of composed legs to LegSpec, checked against the legacy adapter path.

Every existing leg shape must compile to identical KernelInputs whether it goes through
``Leg.to_common_instrument()`` or straight to ``LegSpec``. The direct path adds grid checks
for dated events and rolls event anchors with the accrual boundaries.
"""

from dataclasses import dataclass, fields
from importlib.util import find_spec

import numpy as np

from quant_toolkit.common.object import ValidationException
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.dates.enums import FixingType
from quant_toolkit.finance.instruments.enums import AmortizationType, MarginTreatment, PrincipalExchange
from quant_toolkit.finance.instruments.leg import (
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
    payment_frequency=Frequency.Quarterly,
    day_count_method=DayCountMethod.Actual360,
    business_day_convention=BDC.ModifiedFollowing,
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
            payment_delay=Term.from_str("2BD"),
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
            payment_frequency=Frequency.Monthly,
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
    return compile_portfolio(
        [
            leg_spec(leg, (-1.0) ** i, FUNDING, projection_curve_name(leg, DEFAULT_PROJECTION), i)
            for i, leg in enumerate(legs)
        ]
    )


def _adapted(*legs: Leg) -> KernelInputs:
    contracts = [leg.to_common_instrument() for leg in legs]
    return compile_portfolio(
        [
            leg_spec(leg, (-1.0) ** i, FUNDING, projection_curve_name(leg, DEFAULT_PROJECTION), i)
            for i, leg in enumerate(contracts)
        ]
    )


def _assert_same_inputs(test: UnitTest, actual: KernelInputs, expected: KernelInputs) -> None:
    for field in fields(KernelInputs):
        with test.subTest(column=field.name):
            a, e = getattr(actual, field.name), getattr(expected, field.name)
            if isinstance(e, np.ndarray):
                test.assertEqual(a.dtype, e.dtype)
            np.testing.assert_array_equal(a, e)


def _market() -> MarketContext:
    # The origin precedes the first in-advance fixing, so every flow is projected.
    dates = np.array(["2025-06-02", "2028-01-02", "2031-01-02"], dtype="datetime64[D]")
    t = (dates - dates[0]).astype(np.float64) / 365.0
    sofr = YieldCurve.build(dates, np.exp(-0.03 * t), key=str(SOFR))
    term = YieldCurve.build(dates, np.exp(-0.032 * t), key=str(TERM_SOFR))
    return MarketContext(Date(2025, 6, 2), {str(SOFR): sofr, str(TERM_SOFR): term, FUNDING: sofr})


@dataclass(frozen=True)
class _LegBook:
    """Minimal LegInstrument holding composed legs, standing in for stage-3 products."""

    legs: tuple[tuple[Leg, float], ...]
    currency: str = "USD"
    index_name: str = "USD.SOFR.1D"
    funding_id: str = "STDCSA"


class TestDirectLoweringParity(UnitTest):
    def test_each_shape_compiles_to_the_adapter_columns(self):
        for name, leg in _shapes().items():
            with self.subTest(shape=name):
                _assert_same_inputs(self, _direct(leg), _adapted(leg))

    def test_portfolio_columns_pv_and_risk_match_the_adapter(self):
        legs = list(_shapes().values())
        actual, expected = PricingProgram(_direct(*legs)), PricingProgram(_adapted(*legs))
        _assert_same_inputs(self, actual.inputs, expected.inputs)
        market = _market()
        backends = [Backend.Numpy, Backend.Numba] if find_spec("numba") else [Backend.Numpy]
        for backend in backends:
            with self.subTest(backend=backend.name):
                result = actual.reprice(market, backend=backend)
                reference = expected.reprice(market, backend=backend)
                self.assertTrue(np.all(np.isfinite(result.instrument_pv)))
                np.testing.assert_array_equal(result.flow_pv, reference.flow_pv)
                np.testing.assert_array_equal(result.leg_pv, reference.leg_pv)
                np.testing.assert_array_equal(result.instrument_pv, reference.instrument_pv)
        if Backend.Numba in backends:
            np.testing.assert_array_equal(
                actual.pillar_gradient(market).values, expected.pillar_gradient(market).values
            )

    def test_cashflow_report_isolation_through_the_leg_pricer(self):
        shapes = _shapes()
        book = _LegBook(((shapes["dated balances, both exchanges"], 1.0), (shapes["compounded SOFR"], -1.0)))
        program = LegPricer().compile([book])
        adapted = _LegBook(tuple((leg.to_common_instrument(), sign) for leg, sign in book.legs))
        _assert_same_inputs(self, program.inputs, LegPricer().compile([adapted]).inputs)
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

    def test_leg_pricer_signs_and_projects_each_leg_like_the_adapter(self):
        shapes = _shapes()
        receive, pay = shapes["fixed step-up"], shapes["term float"]
        direct = LegPricer().compile([_LegBook(((receive, 1.0), (pay, -1.0)))])
        adapted = LegPricer().compile(
            [_LegBook(((receive.to_common_instrument(), 1.0), (pay.to_common_instrument(), -1.0)))]
        )
        _assert_same_inputs(self, direct.inputs, adapted.inputs)
        self.assertEqual(direct.inputs.curve_names, [FUNDING, str(TERM_SOFR)])


class TestDirectLoweringResolution(UnitTest):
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
        with self.assertRaisesRegex(ValueError, r"coupon\.events\[1\]\.start_date 2027-02-15 .* inside the period"):
            leg_spec(leg, 1.0, FUNDING, DEFAULT_PROJECTION, 0)

    def test_balance_event_inside_a_period_is_rejected(self):
        leg = _shapes()["fixed bullet"].replace(
            principal=Principal(1e6, amortization=NotionalSchedule((NotionalEvent(Date(2027, 2, 15), 5e5),)))
        )
        with self.assertRaisesRegex(ValueError, r"principal\.amortization\.events\[0\]"):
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
        # Friday. The event governs from that period either way. The legacy path compares the
        # raw anchor and, under Preceding, starts the step one period late.
        coupon = CouponSchedule((CouponEvent(START, FixedCoupon(0.04)), CouponEvent(STEP, FixedCoupon(0.05))))
        annual = dict(payment_frequency=Frequency.Annually, coupon=coupon)
        for bdc, legacy in (
            (BDC.ModifiedFollowing, [0.04, 0.04, 0.05, 0.05]),
            (BDC.Preceding, [0.04, 0.04, 0.04, 0.05]),
        ):
            with self.subTest(bdc=bdc.name):
                leg = _shapes()["fixed bullet"].replace(business_day_convention=bdc, **annual)
                np.testing.assert_array_equal(_direct(leg).fixed_rate, [0.04, 0.04, 0.05, 0.05])
                np.testing.assert_array_equal(_adapted(leg).fixed_rate, legacy)

    def test_generated_principal_dates_must_fall_on_the_coupon_grid(self):
        leg = _shapes()["fixed bullet"].replace(
            payment_frequency=Frequency.Annually,
            principal=Principal(1e6, amortization=Amortization(AmortizationType.StraightLine, start=Date(2026, 7, 15))),
        )
        with self.assertRaisesRegex(ValueError, "do not all fall on coupon payment dates"):
            leg_spec(leg, 1.0, FUNDING, DEFAULT_PROJECTION, 0)

    def test_invalid_leg_is_rejected_before_lowering(self):
        leg = _shapes()["compounded SOFR"].replace(observation=ObservationConvention())
        with self.assertRaisesRegex(ValidationException, "reset_frequency"):
            leg_spec(leg, 1.0, FUNDING, str(SOFR), 0)

    def test_level_pay_on_a_floating_leg_is_not_supported(self):
        leg = _shapes()["compounded SOFR"].replace(
            principal=Principal(1e6, amortization=Amortization(AmortizationType.LevelPay))
        )
        with self.assertRaises(NotImplementedError):
            leg_spec(leg, 1.0, FUNDING, str(SOFR), 0)
