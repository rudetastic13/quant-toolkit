"""Composed leg contracts, editing semantics and parity through the existing compiler."""

from dataclasses import FrozenInstanceError, fields, replace
from importlib.util import find_spec

import numpy as np

from quant_toolkit.common.object import ValidationException
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.instruments import AmortizationType, CommonInstrument, CouponType, PrincipalExchange
from quant_toolkit.finance.instruments.leg import (
    Amortization,
    FixedCoupon,
    FloatingCoupon,
    Leg,
    ObservationConvention,
    Principal,
)
from quant_toolkit.finance.instruments.schedules import (
    CompoundedCouponEvent,
    CouponSchedule,
    FixedCouponEvent,
    FloatingCouponEvent,
    NotionalEvent,
    NotionalSchedule,
)
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.pricing.kernels import compile_portfolio
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.pricers.legs import leg_spec
from quant_toolkit.finance.pricing.types import Backend

START = Date(2026, 1, 15)
STEP = Date(2028, 1, 15)
END = Date(2030, 1, 15)
INDEX = "USD.SOFR.1D"
FUNDING = "USD.STDCSA"
TERMS = dict(
    effective=START,
    maturity=END,
    currency="USD",
    payment_frequency=Frequency.Annually,
    day_count_method=DayCountMethod.Actual360,
)


def _program(*legs: CommonInstrument) -> PricingProgram:
    specs = [leg_spec(leg, 1.0, FUNDING, INDEX, i) for i, leg in enumerate(legs)]
    return PricingProgram(compile_portfolio(specs))


class TestLeg(UnitTest):
    def test_single_coupon_follows_effective_date_and_both_replacement_paths(self):
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=FixedCoupon(0.04))
        for edited in (leg.replace(coupon=FixedCoupon(0.05)), replace(leg, coupon=FixedCoupon(0.05))):
            moved = edited.replace(effective=STEP)
            self.assertEqual(moved.to_common_instrument().coupon_schedule.events, [FixedCouponEvent(STEP, 0.05)])
        self.assertEqual(leg.fixed_rate, 0.04)
        with self.assertRaises(FrozenInstanceError):
            leg.coupon.rate = 0.05

    def test_explicit_dates_stay_fixed_and_coverage_is_revalidated(self):
        schedule = CouponSchedule([FixedCouponEvent(START, 0.04), FixedCouponEvent(STEP, 0.05)])
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=schedule)
        self.assertTrue(leg.is_fixed)
        self.assertFalse(leg.is_constant_coupon)
        with self.assertRaisesRegex(ValueError, "constant"):
            _ = leg.fixed_rate
        moved = leg.replace(effective=Date(2027, 1, 15))
        self.assertEqual(moved.to_common_instrument().coupon_schedule.events[0].start_date, START)
        with self.assertRaisesRegex(ValidationException, "cover"):
            leg.replace(effective=Date(2025, 1, 15))
        with self.assertRaisesRegex(ValidationException, "maturity"):
            leg.replace(maturity=STEP)
        flat = replace(leg, coupon=FixedCoupon(0.0))
        self.assertTrue(flat.is_constant_coupon)
        self.assertEqual(flat.fixed_rate, 0.0)
        self.assertEqual(flat.to_common_instrument().coupon_schedule.events, [FixedCouponEvent(START, 0.0)])

    def test_mixed_schedule_resolves_its_index_and_switches_back_to_fixed(self):
        schedule = CouponSchedule([FixedCouponEvent(START, 0.04), FloatingCouponEvent(STEP, INDEX)])
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=schedule)
        self.assertTrue(leg.has_floating)
        self.assertTrue(leg.is_mixed)
        self.assertFalse(leg.is_floating)
        self.assertFalse(leg.is_fixed)
        self.assertEqual(leg.to_common_instrument().rate_index, INDEX)
        fixed = leg.replace(coupon=FixedCoupon(0.03))
        self.assertIsNone(fixed.rate_index)
        self.assertFalse(fixed.has_floating)

    def test_missing_or_conflicting_schedule_indices_fail_at_construction(self):
        for events in (
            [FloatingCouponEvent(START)],
            [FloatingCouponEvent(START, INDEX), CompoundedCouponEvent(STEP, "USD.FEDFUND.1D")],
        ):
            with self.subTest(events=events), self.assertRaisesRegex(ValidationException, "rate_index"):
                Leg(**TERMS, principal=Principal(1e6), coupon=CouponSchedule(events))

    def test_dated_coupons_validate_and_classify_inside_leg(self):
        fixed = CouponSchedule([FixedCouponEvent(START, 0.0), FixedCouponEvent(STEP, 0.0)])
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=fixed)
        self.assertEqual(leg.fixed_rate, 0.0)
        floating = CouponSchedule([FloatingCouponEvent(START, INDEX), CompoundedCouponEvent(STEP)])
        other = leg.replace(coupon=floating)
        self.assertTrue(other.is_floating)
        self.assertFalse(other.is_mixed)
        self.assertEqual(other.rate_index, INDEX)
        for events in (
            [FixedCouponEvent(START, np.nan)],
            [FloatingCouponEvent(START, INDEX, floor=0.04, cap=0.03)],
            [FixedCouponEvent(START), FloatingCouponEvent(START, INDEX)],
        ):
            with self.subTest(events=events), self.assertRaises(ValidationException):
                leg.replace(coupon=CouponSchedule(events))

    def test_scheduled_balances_can_be_replaced_by_a_bullet_in_one_edit(self):
        changes = NotionalSchedule([NotionalEvent(STEP, 600_000)])
        leg = Leg(**TERMS, coupon=FixedCoupon(0.04), principal=Principal(1e6, amortization=changes))
        bullet = replace(leg, principal=Principal(leg.notional)).to_common_instrument()
        self.assertIsNone(bullet.notional_schedule)
        self.assertIs(bullet.amortization, AmortizationType.Bullet)
        inputs = _program(leg.to_common_instrument(), bullet).inputs
        np.testing.assert_array_equal(inputs.notional, [1e6, 1e6, 600_000, 600_000, 1e6, 1e6, 1e6, 1e6])

    def test_components_validate_their_own_terms(self):
        for build in (
            lambda: Principal(np.nan),
            lambda: Principal(-1),
            lambda: Principal(1e6, exchange="Both"),
            lambda: Principal(1e6, amortization=AmortizationType.StraightLine),
            lambda: Principal(1e6, amortization=NotionalSchedule([NotionalEvent(STEP, -1)])),
            lambda: Principal(1e6, amortization=NotionalSchedule([NotionalEvent(STEP, 1), NotionalEvent(STEP, 2)])),
            lambda: FixedCoupon(np.inf),
            lambda: FloatingCoupon(""),
            lambda: FloatingCoupon(INDEX, coupon_type=CouponType.Fixed),
            lambda: FloatingCoupon(INDEX, spread=np.nan),
            lambda: FloatingCoupon(INDEX, floor=0.05, cap=0.0),
            lambda: ObservationConvention(lookback=Term.from_str("2D")),
            lambda: ObservationConvention(reset_frequency="Daily"),
            lambda: Amortization(AmortizationType.Custom),
            lambda: Amortization(AmortizationType.Bullet, start=START),
            lambda: Amortization(AmortizationType.LevelPay, term=Term.from_str("0Y")),
            lambda: Amortization(AmortizationType.LevelPay, frequency="Monthly"),
        ):
            with self.subTest(build=build), self.assertRaises(ValidationException):
                build()

    def test_contract_validation_runs_again_on_replacement(self):
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=FixedCoupon(0.04))
        for changes in (
            dict(maturity=START),
            dict(principal=1e6),
            dict(day_count_method=DayCountMethod.Unused),
            dict(principal=Principal(1e6, amortization=Amortization(AmortizationType.StraightLine, start=END))),
            dict(
                principal=Principal(
                    1e6, amortization=Amortization(AmortizationType.LevelPay, frequency=Frequency.Monthly)
                )
            ),
            dict(principal=Principal(1e6, amortization=NotionalSchedule([NotionalEvent(END, 1)]))),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationException):
                leg.replace(**changes)


class TestLegAdapter(UnitTest):
    def test_shared_principal_retains_the_interest_only_window_and_balloon(self):
        principal = Principal(
            1e6,
            amortization=Amortization(AmortizationType.LevelPay, start=STEP, term=Term.from_str("8Y")),
            exchange=PrincipalExchange.Final,
        )
        leg = Leg(**TERMS, coupon=FixedCoupon(0.04), principal=principal)
        other = leg.replace(coupon=FixedCoupon(0.05))
        self.assertIs(other.principal, leg.principal)
        self.assertEqual(other.notional, 1e6)
        # Two years of interest only followed by two payments on an eight-year horizon.
        # The final exchange takes the remaining balance. Each rate has its own repayment path.
        balances = []
        for contract in (leg, other):
            inputs = _program(contract.to_common_instrument()).inputs
            outstanding = inputs.notional[~inputs.is_principal]
            payments = inputs.notional[inputs.is_principal]
            np.testing.assert_array_equal(outstanding[:3], [1e6, 1e6, 1e6])
            self.assertEqual(payments.size, 2)
            self.assertEqual(payments[-1], outstanding[-1])
            self.assertGreater(payments[-1], payments[0])
            self.assertAlmostEqual(payments.sum(), 1e6, places=6)
            balances.append(outstanding[-1])
        self.assertGreater(balances[1], balances[0])

    def test_same_balance_path_with_and_without_principal_exchange(self):
        swap_leg = Leg(
            **TERMS,
            coupon=FixedCoupon(0.04),
            principal=Principal(1e6, amortization=Amortization(AmortizationType.StraightLine)),
        )
        loan = swap_leg.replace(principal=replace(swap_leg.principal, exchange=PrincipalExchange.Both))
        swap_inputs = _program(swap_leg.to_common_instrument()).inputs
        loan_inputs = _program(loan.to_common_instrument()).inputs
        self.assertFalse(swap_inputs.is_principal.any())
        np.testing.assert_array_equal(swap_inputs.notional, [1e6, 750_000, 500_000, 250_000])
        np.testing.assert_array_equal(loan_inputs.notional[~loan_inputs.is_principal], swap_inputs.notional)
        np.testing.assert_array_equal(
            loan_inputs.notional[loan_inputs.is_principal], [-1e6, 250_000, 250_000, 250_000, 250_000]
        )

    def test_compiled_columns_and_pricing_match_the_existing_contract(self):
        daily = ObservationConvention(reset_frequency=Frequency.Daily, lookback=Term.from_str("2BD"))
        cpn = FloatingCoupon(INDEX, coupon_type=CouponType.GeometricAveraged, spread=0.001, floor=0.0, cap=0.08)
        floating = Leg(**TERMS, principal=Principal(1e6), coupon=cpn, observation=daily)
        self.assertTrue(floating.is_floating)
        fixed = Leg(
            **TERMS,
            coupon=FixedCoupon(0.04),
            principal=Principal(
                1e6, amortization=Amortization(AmortizationType.LevelPay), exchange=PrincipalExchange.Final
            ),
        )
        adapted = [leg.to_common_instrument() for leg in (fixed, floating)]
        for contract in adapted:
            self.assertEqual(CommonInstrument.from_json(contract.to_json()), contract)
        expected = _program(
            CommonInstrument(
                **TERMS,
                notional=1e6,
                coupon_type=CouponType.Fixed,
                coupon_rate=0.04,
                amortization=AmortizationType.LevelPay,
                principal_exchange=PrincipalExchange.Final,
            ),
            CommonInstrument(
                **TERMS,
                notional=1e6,
                coupon_type=CouponType.GeometricAveraged,
                rate_index=INDEX,
                reset_frequency=Frequency.Daily,
                rate_lookback=Term.from_str("2BD"),
                spread=0.001,
                floor=0.0,
                cap=0.08,
            ),
        )
        actual = _program(*adapted)
        for field in fields(expected.inputs):
            with self.subTest(column=field.name):
                np.testing.assert_array_equal(getattr(actual.inputs, field.name), getattr(expected.inputs, field.name))

        origin = Date(2026, 1, 2)
        dates = np.array(["2026-01-02", "2031-01-02"], dtype="datetime64[D]")
        curve = YieldCurve.build(dates, np.array([1.0, np.exp(-0.03 * 5)]), key=INDEX)
        market = MarketContext(origin, {INDEX: curve, FUNDING: curve})
        reference = expected.reprice(market, backend=Backend.Numpy)
        backends = [Backend.Numpy, Backend.Numba] if find_spec("numba") else [Backend.Numpy]
        for backend in backends:
            with self.subTest(backend=backend):
                result = actual.reprice(market, backend=backend)
                # Allow sub-cent rounding from different reductions of daily compound factors.
                np.testing.assert_allclose(result.flow_pv, reference.flow_pv, rtol=1e-11, atol=1e-7)
                np.testing.assert_allclose(result.instrument_pv, reference.instrument_pv, rtol=1e-11, atol=1e-7)
