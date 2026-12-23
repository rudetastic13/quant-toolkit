"""Amortisation: generated profiles (straight-line, level-pay), dated balances, the window terms,
and the principal flows lowered from the per-period notional."""

import numpy as np

from quant_toolkit.common.object import ValidationException
from quant_toolkit.common.testing import UnitTest
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.instruments.enums import AmortizationType, PrincipalExchange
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
    Principal,
)
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve
from quant_toolkit.finance.pricing.engines.numpy.program import NumpyProgram
from quant_toolkit.finance.pricing.kernels import compile_portfolio
from quant_toolkit.finance.pricing.pricers.legs import leg_spec

EFFECTIVE = Date(2026, 1, 15)
MATURITY = Date(2031, 1, 15)
FACE = 1e6
RATE = 0.04
SOFR = CurveKey.parse("USD.SOFR.1D")


def _leg(
    amortization: Amortization | NotionalSchedule = Amortization(),
    *,
    face: float = FACE,
    exchange: PrincipalExchange = PrincipalExchange.Final,
    coupon=FixedCoupon(RATE),
    **terms,
) -> Leg:
    """A validated annual fixed leg, as a product would hand it to lowering."""
    fields = dict(
        effective=EFFECTIVE,
        maturity=MATURITY,
        currency="USD",
        payment=PaymentConvention(
            payment_frequency=terms.pop("payment_frequency", Frequency.Annually),
            day_count_method=DayCountMethod.Actual360,
            bdc_accrual=BDC.ModifiedFollowing,
        ),
        coupon=coupon,
        principal=Principal(face, amortization=amortization, exchange=exchange),
    )
    fields.update(terms)
    leg = Leg(**fields)
    leg.validate()
    return leg


def _profile(leg: Leg) -> np.ndarray:
    return leg_spec(leg, 1.0, "USD.STDCSA", str(SOFR), 0).notional


def _flows(leg: Leg):
    """(schedule, interest per period, principal paid per payment date) from the compiled program."""
    spec = leg_spec(leg, 1.0, "USD.STDCSA", str(SOFR), 0)
    ki = compile_portfolio([spec])
    n = spec.schedule.n_periods
    dates = np.array(["2026-01-15", "2031-01-15"], dtype="datetime64[D]")
    sofr = YieldCurve.build(dates, np.array([1.0, np.exp(-0.03 * 5)]), key=str(SOFR))
    result = NumpyProgram(ki).reprice(MarketContext(EFFECTIVE, {str(SOFR): sofr, "USD.STDCSA": sofr}))
    cash = ki.notional * result.rate * ki.period_frac
    principal = np.zeros(n)
    principal[np.isin(spec.schedule.payment_dates, ki.pay_dates[n:])] = cash[n:]
    return spec.schedule, cash[:n], principal, result


class TestGeneratedProfiles(UnitTest):
    def test_bullet_is_the_face_throughout(self):
        leg = _leg()
        self.assertIs(leg.principal.amortization.method, AmortizationType.Bullet)
        np.testing.assert_array_equal(_profile(leg), np.full(5, FACE))

    def test_straight_line_repays_equal_principal_each_period(self):
        leg = _leg(Amortization(AmortizationType.StraightLine))
        np.testing.assert_allclose(_profile(leg), [1e6, 8e5, 6e5, 4e5, 2e5])
        _, interest, principal, _ = _flows(leg)
        np.testing.assert_allclose(principal, np.full(5, 2e5))
        self.assertTrue(np.all(np.diff(interest) < 0))  # interest falls with the balance

    def test_level_pay_has_a_constant_total_payment(self):
        schedule, interest, principal, _ = _flows(_leg(Amortization(AmortizationType.LevelPay)))
        total = interest + principal
        np.testing.assert_allclose(total, total[0], rtol=1e-12)
        self.assertAlmostEqual(principal.sum(), FACE, places=6)
        self.assertTrue(np.all(np.diff(principal) > 0))  # principal share grows as interest shrinks
        # the closed form on the schedule's own fractions
        growth = 1.0 + RATE * schedule.period_fracs
        self.assertAlmostEqual(total[0], FACE / np.cumprod(1.0 / growth).sum(), places=6)

    def test_level_pay_is_resolved_when_the_fixed_rate_steps(self):
        step_up = CouponSchedule(
            (CouponEvent(EFFECTIVE, FixedCoupon(0.04)), CouponEvent(Date(2028, 1, 15), FixedCoupon(0.06)))
        )
        _, interest, principal, _ = _flows(_leg(Amortization(AmortizationType.LevelPay), coupon=step_up))
        total = interest + principal
        np.testing.assert_allclose(total[:2], total[0], rtol=1e-12)  # held at 4%
        np.testing.assert_allclose(total[2:], total[2], rtol=1e-12)  # re-solved at 6%, then held
        self.assertGreater(total[2], total[0])
        self.assertAlmostEqual(principal.sum(), FACE, places=6)

    def test_level_pay_on_a_floating_leg_is_rate_dependent(self):
        level_pay = Amortization(AmortizationType.LevelPay)
        with self.assertRaises(NotImplementedError):
            _profile(_leg(level_pay, coupon=FloatingCoupon(SOFR)))
        switch = CouponSchedule(
            (CouponEvent(EFFECTIVE, FixedCoupon(0.04)), CouponEvent(Date(2029, 1, 15), FloatingCoupon(SOFR)))
        )
        with self.assertRaises(NotImplementedError):
            _profile(_leg(level_pay, coupon=switch))


class TestAmortisationWindow(UnitTest):
    def test_interest_only_then_level_pay_to_a_balloon_at_maturity(self):
        leg = _leg(Amortization(AmortizationType.LevelPay, start=Date(2028, 1, 15), term=Term.from_str("8Y")))
        _, interest, principal, _ = _flows(leg)
        profile = _profile(leg)
        np.testing.assert_array_equal(profile[:2], FACE)  # interest-only
        np.testing.assert_array_equal(principal[:2], 0.0)
        self.assertTrue(0 < profile[4] < profile[3] < profile[2] == FACE)
        total = interest + principal
        np.testing.assert_allclose(total[2:4], total[2], rtol=1e-12)  # level while amortising
        self.assertAlmostEqual(principal[4], profile[4], places=6)  # the balloon is what is left
        self.assertGreater(principal[4], total[2])
        self.assertAlmostEqual(principal.sum(), FACE, places=6)

    def test_balloon_date_before_maturity(self):
        leg = _leg(Amortization(AmortizationType.StraightLine, end=Date(2029, 1, 15), term=Term.from_str("6Y")))
        _, interest, principal, _ = _flows(leg)
        np.testing.assert_allclose(_profile(leg), [1e6, 1e6 - 1e6 / 6, 1e6 - 2e6 / 6, 0.0, 0.0])
        # balloon on the amortization end date
        np.testing.assert_allclose(principal, [1e6 / 6, 1e6 / 6, 1e6 - 2e6 / 6, 0.0, 0.0])
        np.testing.assert_array_equal(interest[3:], 0.0)  # nothing outstanding afterwards

    def test_annual_principal_on_quarterly_coupons(self):
        leg = _leg(
            Amortization(AmortizationType.StraightLine, frequency=Frequency.Annually),
            payment_frequency=Frequency.Quarterly,
        )
        schedule, _, principal, _ = _flows(leg)
        self.assertEqual(schedule.n_periods, 20)
        np.testing.assert_allclose(_profile(leg), np.repeat([1e6, 8e5, 6e5, 4e5, 2e5], 4))  # flat within each year
        paid = principal[principal > 0]
        self.assertEqual(paid.size, 5)
        np.testing.assert_allclose(paid, 2e5)
        np.testing.assert_array_equal(np.flatnonzero(principal), [3, 7, 11, 15, 19])  # on the anniversaries

    def test_level_pay_on_the_slower_principal_grid_is_level_per_year(self):
        leg = _leg(
            Amortization(AmortizationType.LevelPay, frequency=Frequency.Annually),
            payment_frequency=Frequency.Quarterly,
        )
        _, interest, principal, _ = _flows(leg)
        yearly = (interest + principal).reshape(5, 4).sum(axis=1)
        np.testing.assert_allclose(yearly, yearly[0], rtol=1e-12)
        self.assertAlmostEqual(principal.sum(), FACE, places=6)

    def test_principal_grid_must_nest_in_the_coupon_grid(self):
        with self.assertRaises(ValidationException):  # faster than the coupon: rejected by validation
            _leg(Amortization(AmortizationType.StraightLine, frequency=Frequency.Monthly))
        off_grid = _leg(  # starts off the coupon grid: only the generated schedule shows it
            Amortization(AmortizationType.StraightLine, start=Date(2026, 2, 15), frequency=Frequency.Annually),
            payment_frequency=Frequency.Quarterly,
        )
        with self.assertRaises(ValueError):
            _profile(off_grid)

    def test_window_must_lie_inside_the_contract(self):
        windows = (
            dict(start=Date(2025, 1, 15)),
            dict(end=Date(2032, 1, 15)),
            dict(start=Date(2029, 1, 15), end=Date(2028, 1, 15)),
            dict(term=Term.from_str("0Y")),
        )
        for window in windows:
            with self.subTest(**{k: str(v) for k, v in window.items()}), self.assertRaises(ValidationException):
                _leg(Amortization(AmortizationType.StraightLine, **window))

    def test_seasoned_loan_solves_from_todays_balance(self):
        # originated earlier with curtailments we do not know: today's outstanding is the face,
        # amortising from today over the remaining term, so the payment is recomputed from it
        _, interest, principal, _ = _flows(_leg(Amortization(AmortizationType.LevelPay), face=785_978.58))
        self.assertAlmostEqual(principal.sum(), 785_978.58, places=6)
        np.testing.assert_allclose(interest + principal, (interest + principal)[0], rtol=1e-12)


class TestDatedBalances(UnitTest):
    def test_events_say_what_is_outstanding_from_when(self):
        # 2028-01-15 is a Saturday: the event rolls with the accrual boundary to Monday's period.
        balances = NotionalSchedule((NotionalEvent(Date(2028, 1, 15), 6e5), NotionalEvent(Date(2029, 1, 15), 3e5)))
        leg = _leg(balances)
        np.testing.assert_allclose(_profile(leg), [1e6, 1e6, 6e5, 3e5, 3e5])
        _, _, principal, _ = _flows(leg)
        np.testing.assert_allclose(
            principal, [0.0, 4e5, 3e5, 0.0, 3e5]
        )  # known curtailments, then the rest at maturity

    def test_events_must_be_in_date_order(self):
        inverted = NotionalSchedule((NotionalEvent(Date(2029, 1, 15), 3e5), NotionalEvent(Date(2028, 1, 15), 6e5)))
        with self.assertRaises(ValidationException) as raised:
            _leg(inverted)
        paths = [failure.path for failure in raised.exception.result.failures]
        self.assertEqual(paths, ["principal.amortization.events[1].start_date"])

    def test_amortising_swap_leg_steps_its_notional_without_principal_flows(self):
        leg = _leg(Amortization(AmortizationType.StraightLine), exchange=PrincipalExchange.Unused)
        ki = compile_portfolio([leg_spec(leg, 1.0, "USD.STDCSA", str(SOFR), 0)])
        self.assertEqual(ki.n_flows, 5)  # coupons only
        np.testing.assert_allclose(ki.notional, [1e6, 8e5, 6e5, 4e5, 2e5])
