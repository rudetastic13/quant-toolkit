"""Composed leg contracts, editing semantics, validation and what they compile to."""

from dataclasses import FrozenInstanceError, fields, replace

import numpy as np

from quant_toolkit.common.object import ValidationException
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.instruments import AmortizationType, CouponType, PrincipalExchange
from quant_toolkit.finance.instruments.leg import (
    PaymentConvention,
    Amortization,
    CouponEvent,
    CouponRow,
    CouponSchedule,
    FixedCoupon,
    FloatingCoupon,
    Leg,
    ObservationConvention,
    Principal,
    RateKind,
    NotionalEvent,
    NotionalSchedule,
)
from quant_toolkit.finance.instruments.enums import InstrumentValidationType, MarginTreatment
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
KEY = CurveKey.parse(INDEX)
FUNDING = "USD.STDCSA"
TERMS = dict(
    effective=START,
    maturity=END,
    currency="USD",
    payment=PaymentConvention(
        payment_frequency=Frequency.Annually,
        day_count_method=DayCountMethod.Actual360,
    ),
)


def _program(*legs: Leg) -> PricingProgram:
    """Compile validated legs, one instrument each, as a product would hand them over."""
    for leg in legs:
        leg.validate()
    specs = [leg_spec(leg, 1.0, FUNDING, INDEX, i) for i, leg in enumerate(legs)]
    return PricingProgram(compile_portfolio(specs))


class TestCouponRow(UnitTest):
    def test_fixed_rate_preserves_sign_and_leaves_bounds_unset(self):
        row = FixedCoupon(-0.005).to_row()
        self.assertEqual(row, CouponRow(RateKind.Fixed, fixed_rate=-0.005))
        self.assertIsNone(row.index_floor)
        self.assertIsNone(row.floor)
        self.assertIsNone(row.cap)

    def test_floating_terms_preserve_zero_and_optional_bounds(self):
        coupon = FloatingCoupon(
            KEY,
            rate_kind=RateKind.Compounded,
            spread=-0.002,
            index_floor=0.0,
            cap=0.07,
            margin_treatment=MarginTreatment.Exclusive,
        )
        row = coupon.to_row()
        self.assertIs(row.rate_kind, RateKind.Compounded)
        self.assertIs(row.margin, MarginTreatment.Exclusive)
        self.assertEqual(row.spread, -0.002)
        self.assertEqual(row.index_floor, 0.0)
        self.assertEqual(row.cap, 0.07)
        self.assertIsNone(row.floor)
        self.assertEqual(replace(coupon, floor=-0.01, cap=None).to_row().floor, -0.01)


class TestLeg(UnitTest):
    def test_single_coupon_follows_effective_date_and_both_replacement_paths(self):
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=FixedCoupon(0.04))
        for edited in (leg.replace(coupon=FixedCoupon(0.05)), replace(leg, coupon=FixedCoupon(0.05))):
            moved = edited.replace(effective=STEP)
            inputs = _program(moved).inputs
            self.assertEqual(inputs.reset_starts[0], STEP.to_numpy())
            np.testing.assert_array_equal(inputs.fixed_rate, 0.05)
        self.assertEqual(leg.fixed_rate, 0.04)
        with self.assertRaises(FrozenInstanceError):
            leg.coupon.rate = 0.05

    def test_explicit_dates_stay_fixed_and_coverage_is_checked(self):
        schedule = CouponSchedule((CouponEvent(START, FixedCoupon(0.04)), CouponEvent(STEP, FixedCoupon(0.05))))
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=schedule)
        self.assertTrue(leg.is_fixed)
        self.assertFalse(leg.is_constant_coupon)
        with self.assertRaisesRegex(ValueError, "constant"):
            _ = leg.fixed_rate
        moved = leg.replace(effective=Date(2027, 1, 15))
        self.assertEqual(moved.coupon.events[0].start_date, START)
        # The earlier event governs the first period; the step stays on its own date.
        np.testing.assert_array_equal(_program(moved).inputs.fixed_rate, [0.04, 0.05, 0.05])
        with self.assertRaisesRegex(ValidationException, "cover"):
            leg.replace(effective=Date(2025, 1, 15)).validate()
        with self.assertRaisesRegex(ValidationException, "maturity"):
            leg.replace(maturity=STEP).validate()
        flat = replace(leg, coupon=FixedCoupon(0.0))
        self.assertTrue(flat.is_constant_coupon)
        self.assertEqual(flat.fixed_rate, 0.0)
        np.testing.assert_array_equal(_program(flat).inputs.fixed_rate, 0.0)

    def test_mixed_schedule_resolves_its_index_and_switches_back_to_fixed(self):
        schedule = CouponSchedule((CouponEvent(START, FixedCoupon(0.04)), CouponEvent(STEP, FloatingCoupon(KEY))))
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=schedule)
        self.assertTrue(leg.has_floating)
        self.assertTrue(leg.is_mixed)
        self.assertFalse(leg.is_floating)
        self.assertFalse(leg.is_fixed)
        self.assertEqual(leg.rate_index, KEY)
        fixed = leg.replace(coupon=FixedCoupon(0.03))
        self.assertIsNone(fixed.rate_index)
        self.assertFalse(fixed.has_floating)

    def test_only_projection_keys_can_be_used_for_fixings(self):
        for key in (INDEX, None, CurveKey.discount("USD", "STDCSA"), 1):
            with self.subTest(key=key), self.assertRaisesRegex(ValidationException, "projection CurveKey"):
                FloatingCoupon(key).validate()
        with self.assertRaisesRegex(ValidationException, "currency"):
            Leg(
                **TERMS, principal=Principal(1e6), coupon=FloatingCoupon(CurveKey.projection("GBP", "SONIA"))
            ).validate()
        events = (
            CouponEvent(START, FloatingCoupon(KEY)),
            CouponEvent(STEP, FloatingCoupon(CurveKey.projection("USD", "FEDFUND"))),
        )
        with self.assertRaisesRegex(ValidationException, "single rate_index"):
            Leg(**TERMS, principal=Principal(1e6), coupon=CouponSchedule(events)).validate()

    def test_dated_coupons_validate_and_classify_inside_leg(self):
        fixed = CouponSchedule((CouponEvent(START, FixedCoupon(0.0)), CouponEvent(STEP, FixedCoupon(0.0))))
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=fixed)
        self.assertEqual(leg.fixed_rate, 0.0)
        compounded = FloatingCoupon(KEY, rate_kind=RateKind.Compounded)
        floating = CouponSchedule((CouponEvent(START, FloatingCoupon(KEY)), CouponEvent(STEP, compounded)))
        other = leg.replace(coupon=floating, observation=ObservationConvention(reset_frequency=Frequency.Daily))
        self.assertTrue(other.is_floating)
        self.assertFalse(other.is_mixed)
        self.assertEqual(other.rate_index, KEY)
        for build in (
            lambda: CouponEvent(START, FixedCoupon(np.nan)),
            lambda: CouponEvent(START, FloatingCoupon(KEY, floor=0.04, cap=0.03)),
            lambda: CouponEvent(START, floating),
            lambda: CouponEvent("2026-01-15", compounded),
            lambda: CouponSchedule(()),
            lambda: CouponSchedule(list(fixed.events)),
            lambda: CouponSchedule((fixed.events[0], fixed.events[0])),
            lambda: CouponSchedule(tuple(reversed(fixed.events))),
            lambda: NotionalSchedule(fixed.events),
        ):
            with self.subTest(build=build), self.assertRaises(ValidationException):
                build().validate()
        with self.assertRaises(FrozenInstanceError):
            fixed.events[0].coupon = compounded

    def test_aggregate_coupons_require_a_reset_grid(self):
        for kind in (RateKind.Averaged, RateKind.Compounded):
            rule = FloatingCoupon(KEY, rate_kind=kind)
            for coupon in (rule, CouponSchedule((CouponEvent(START, rule),))):
                for reset in (None, Frequency.Once, Frequency.Quarterly):
                    with (
                        self.subTest(kind=kind, reset=reset),
                        self.assertRaisesRegex(ValidationException, "reset_frequency"),
                    ):
                        Leg(
                            **TERMS,
                            principal=Principal(1e6),
                            coupon=coupon,
                            observation=ObservationConvention(reset_frequency=reset),
                        ).validate()
        term = FloatingCoupon(CurveKey.parse("USD.CME-TERM-SOFR.3M"), rate_kind=RateKind.Compounded)
        leg = Leg(
            **TERMS,
            principal=Principal(1e6),
            coupon=term,
            observation=ObservationConvention(reset_frequency=Frequency.Quarterly),
        )
        self.assertEqual(leg.rate_index, term.rate_index)

    def test_native_documents_and_compiled_rate_codes(self):
        from quant_toolkit.finance.pricing.types import RateKind as EngineKind

        self.assertIs(EngineKind, RateKind)
        rules = (
            FixedCoupon(0.04),
            FloatingCoupon(KEY),
            FloatingCoupon(
                KEY, rate_kind=RateKind.Compounded, margin_treatment=MarginTreatment.Exclusive, spread=0.001
            ),
            FloatingCoupon(KEY, rate_kind=RateKind.Averaged, floor=0.0),
        )
        self.assertEqual([int(rule.rate_kind) for rule in rules], [0, 1, 2, 3])
        schedule = CouponSchedule(tuple(CouponEvent(Date(2026 + j, 1, 15), rule) for j, rule in enumerate(rules)))
        leg = Leg(
            **TERMS,
            principal=Principal(1e6),
            coupon=schedule,
            observation=ObservationConvention(reset_frequency=Frequency.Daily),
        )
        document = leg.serialize()
        self.assertEqual(document["coupon"]["events"][2]["coupon"]["rate_index"], INDEX)
        restored = Leg.from_json(leg.to_json())
        self.assertEqual(restored, leg)
        self.assertIsInstance(restored.rate_index, CurveKey)
        inputs = _program(restored).inputs
        np.testing.assert_array_equal(inputs.rate_kind, [0, 1, 2, 3])
        self.assertEqual(inputs.margin[2], MarginTreatment.Exclusive)
        flat = leg.replace(coupon=rules[2])
        np.testing.assert_array_equal(_program(flat).inputs.margin, MarginTreatment.Exclusive)
        self.assertEqual(Leg.from_json(flat.to_json()), flat)
        with self.assertRaisesRegex(ValidationException, "projection CurveKey"):
            FloatingCoupon.deserialize({**rules[1].serialize(), "rate_index": FUNDING}).validate()

    def test_scheduled_balances_can_be_replaced_by_a_bullet_in_one_edit(self):
        changes = NotionalSchedule((NotionalEvent(STEP, 600_000),))
        leg = Leg(**TERMS, coupon=FixedCoupon(0.04), principal=Principal(1e6, amortization=changes))
        bullet = replace(leg, principal=Principal(leg.notional))
        self.assertIs(bullet.principal.amortization.method, AmortizationType.Bullet)
        inputs = _program(leg, bullet).inputs
        np.testing.assert_array_equal(inputs.notional, [1e6, 1e6, 600_000, 600_000, 1e6, 1e6, 1e6, 1e6])

    def test_components_validate_their_own_terms(self):
        for build in (
            lambda: Principal(np.nan),
            lambda: Principal(-1),
            lambda: Principal(1e6, exchange="Both"),
            lambda: Principal(1e6, amortization=AmortizationType.StraightLine),
            lambda: Principal(1e6, amortization=NotionalSchedule((NotionalEvent(STEP, -1),))),
            lambda: Principal(1e6, amortization=NotionalSchedule((NotionalEvent(STEP, 1), NotionalEvent(STEP, 2)))),
            lambda: FixedCoupon(np.inf),
            lambda: FloatingCoupon(""),
            lambda: FloatingCoupon(KEY, rate_kind=RateKind.Fixed),
            lambda: FloatingCoupon(KEY, rate_kind=CouponType.Floating),
            lambda: FloatingCoupon(KEY, rate_kind=1),
            lambda: FixedCoupon(True),
            lambda: FloatingCoupon(KEY, floor="0.0"),
            lambda: FloatingCoupon(KEY, spread=np.nan),
            lambda: FloatingCoupon(KEY, floor=0.05, cap=0.0),
            lambda: ObservationConvention(lookback=Term.from_str("2D")),
            lambda: ObservationConvention(reset_frequency="Daily"),
            lambda: Amortization(AmortizationType.Custom),
            lambda: Amortization(AmortizationType.Bullet, start=START),
            lambda: Amortization(AmortizationType.LevelPay, term=Term.from_str("0Y")),
            lambda: Amortization(AmortizationType.LevelPay, frequency="Monthly"),
        ):
            with self.subTest(build=build), self.assertRaises(ValidationException):
                build().validate()

    def test_explicit_validation_collects_nested_paths_and_raises_the_same_report(self):
        invalid = Leg(
            **TERMS,
            coupon=CouponSchedule(
                (
                    CouponEvent(START, FixedCoupon(np.nan)),
                    CouponEvent(STEP, FloatingCoupon(INDEX)),
                )
            ),
            principal=Principal(-1, amortization=NotionalSchedule((NotionalEvent(STEP, -2),))),
            observation=ObservationConvention(reset_frequency="Daily"),
        )
        result = invalid.validate(None)
        self.assertCountEqual(
            [error.path for error in result.failures],
            [
                "coupon.events[0].coupon.rate",
                "coupon.events[1].coupon.rate_index",
                "principal.notional",
                "principal.amortization.events[0].notional",
                "observation.reset_frequency",
            ],
        )
        projections = result.by_category(InstrumentValidationType.InvalidProjection)
        self.assertEqual(
            [issue.path for issue in projections], ["coupon.events[1].coupon.rate_index", "observation.reset_frequency"]
        )
        with self.assertRaises(ValidationException) as exc:
            invalid.validate()
        self.assertEqual(exc.exception.result, result)
        repaired = invalid.replace(coupon=FloatingCoupon(KEY), principal=Principal(1e6))
        self.assertTrue(repaired.validate(None).has_failures)
        self.assertFalse(replace(repaired, observation=ObservationConvention()).validate())

    def test_currency_and_index_errors_identify_the_affected_event(self):
        events = (
            CouponEvent(START, FloatingCoupon(CurveKey.projection("GBP", "SONIA"))),
            CouponEvent(STEP, FloatingCoupon(KEY)),
        )
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=CouponSchedule(events))
        issues = leg.validate(None).by_category(InstrumentValidationType.InvalidProjection)
        self.assertEqual(
            [issue.path for issue in issues],
            [
                "coupon.events[0].coupon.rate_index",
                "coupon.events[1].coupon.rate_index",
            ],
        )

    def test_missing_dates_do_not_mask_independent_failures(self):
        leg = Leg(
            effective=None,
            maturity=None,
            first_regular_accrual_date=STEP,
            last_regular_accrual_date=START,
            payment=PaymentConvention(
                payment_frequency=Frequency.Annually,
                day_count_method=DayCountMethod.Unused,
                payment_calendar="",
            ),
            currency="",
            principal=Principal(
                -1,
                amortization=Amortization(
                    AmortizationType.LevelPay, frequency=Frequency.Monthly, start="wrong", end="wrong"
                ),
            ),
            coupon=FloatingCoupon(KEY, rate_kind=RateKind.Compounded, spread=np.nan),
        )
        errors = leg.validate(None).failures
        self.assertCountEqual(
            [error.message for error in errors],
            [
                "effective must be a Date",
                "maturity must be a Date",
                "first regular accrual date cannot follow the last",
                "currency is required",
                "a day count method is required",
                "payment_calendar must name a calendar",
                "notional must be finite and nonnegative",
                "amortization start must be a Date",
                "amortization end must be a Date",
                "principal frequency is faster than payment frequency",
                "spread must be finite",
                "averaged and compounded coupons require an explicit reset_frequency",
            ],
        )
        with self.assertRaises(ValidationException) as exc:
            leg.validate()
        self.assertEqual(exc.exception.triggering_messages, errors)

    def test_checks_using_the_remaining_date_still_run(self):
        events = (CouponEvent(STEP, FixedCoupon(np.nan)), CouponEvent(END, FixedCoupon(0.03)))
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=CouponSchedule(events))
        for changes, message in (
            (dict(effective=None), "must precede maturity"),
            (dict(maturity=None), "cover the effective date"),
        ):
            with self.subTest(changes=changes):
                errors = leg.replace(**changes).validate(None).failures
                self.assertEqual(len(errors), 3)
                self.assertTrue(any(message in error.message for error in errors))

    def test_validation_of_replaced_terms(self):
        leg = Leg(**TERMS, principal=Principal(1e6), coupon=FixedCoupon(0.04))
        for changes in (
            dict(maturity=START),
            dict(effective="2026-01-15"),
            dict(payment=replace(leg.payment, payment_delay=Term.from_str("-1BD"))),
            dict(payment=replace(leg.payment, payment_calendar="")),
            dict(first_regular_accrual_date=END),
            dict(coupon=FloatingCoupon(KEY), observation=ObservationConvention(reset_frequency=Frequency.Daily)),
            dict(coupon=CouponEvent(START, FixedCoupon(0.05))),  # a dated event is not a coupon rule
            dict(observation="Daily"),
            dict(principal=1e6),
            dict(payment=replace(leg.payment, day_count_method=DayCountMethod.Unused)),
            dict(principal=Principal(1e6, amortization=Amortization(AmortizationType.StraightLine, start=END))),
            dict(
                principal=Principal(
                    1e6, amortization=Amortization(AmortizationType.LevelPay, frequency=Frequency.Monthly)
                )
            ),
            dict(principal=Principal(1e6, amortization=NotionalSchedule((NotionalEvent(END, 1),)))),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationException):
                leg.replace(**changes).validate()


class TestLegCompilation(UnitTest):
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
            inputs = _program(contract).inputs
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
        swap_inputs = _program(swap_leg).inputs
        loan_inputs = _program(loan).inputs
        self.assertFalse(swap_inputs.is_principal.any())
        np.testing.assert_array_equal(swap_inputs.notional, [1e6, 750_000, 500_000, 250_000])
        np.testing.assert_array_equal(loan_inputs.notional[~loan_inputs.is_principal], swap_inputs.notional)
        np.testing.assert_array_equal(
            loan_inputs.notional[loan_inputs.is_principal], [-1e6, 250_000, 250_000, 250_000, 250_000]
        )

    def test_reloaded_legs_compile_and_price_identically(self):
        daily = ObservationConvention(reset_frequency=Frequency.Daily, lookback=Term.from_str("2BD"))
        cpn = FloatingCoupon(KEY, rate_kind=RateKind.Compounded, spread=0.001, floor=0.0, cap=0.08)
        floating = Leg(**TERMS, principal=Principal(1e6), coupon=cpn, observation=daily)
        self.assertTrue(floating.is_floating)
        fixed = Leg(
            **TERMS,
            coupon=FixedCoupon(0.04),
            principal=Principal(
                1e6, amortization=Amortization(AmortizationType.LevelPay), exchange=PrincipalExchange.Final
            ),
        )
        original = _program(fixed, floating)
        reloaded = _program(*(Leg.from_json(leg.to_json()) for leg in (fixed, floating)))
        for field in fields(original.inputs):
            with self.subTest(column=field.name):
                np.testing.assert_array_equal(
                    getattr(reloaded.inputs, field.name), getattr(original.inputs, field.name)
                )

        origin = Date(2026, 1, 2)
        dates = np.array(["2026-01-02", "2031-01-02"], dtype="datetime64[D]")
        curve = YieldCurve.build(dates, np.array([1.0, np.exp(-0.03 * 5)]), key=INDEX)
        market = MarketContext(origin, {INDEX: curve, FUNDING: curve})
        reference = original.reprice(market, backend=Backend.Numpy)
        backends = [Backend.Numpy, Backend.Numba]
        np.testing.assert_array_equal(reloaded.pillar_gradient(market).values, original.pillar_gradient(market).values)
        for backend in backends:
            with self.subTest(backend=backend):
                result = reloaded.reprice(market, backend=backend)
                # Allow sub-cent rounding from different reductions of daily compound factors.
                np.testing.assert_allclose(result.flow_pv, reference.flow_pv, rtol=1e-11, atol=1e-7)
                np.testing.assert_allclose(result.instrument_pv, reference.instrument_pv, rtol=1e-11, atol=1e-7)
