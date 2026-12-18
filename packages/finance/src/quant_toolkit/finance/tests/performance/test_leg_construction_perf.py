"""Measure construction, explicit validation and adaptation to existing pricers.

Run this file with ``python -m pytest --no-cov -s``. Each call builds the
contract and its coupon terms from shared scalar inputs. Only the shared
principal case reuses the amortization rule or notional schedule. The
benchmark excludes payment grid generation, market binding and pricing.
The two construction-only cases defer validation. Both the validated and
adapted cases check the entire tree. CommonInstrument validates on creation.
"""

from quant_toolkit.common.testing import PerformanceTest
from quant_toolkit.common.testing.benchmark import Benchmark, BenchmarkSuite, expects_dir_for
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments import AmortizationType, CommonInstrument, CouponType
from quant_toolkit.finance.instruments import schedules as legacy
from quant_toolkit.finance.instruments.leg import (
    Amortization,
    CouponEvent,
    CouponSchedule,
    FixedCoupon,
    FloatingCoupon,
    Leg,
    ObservationConvention,
    NotionalEvent,
    NotionalSchedule,
    Principal,
    RateKind,
)

START = Date(2026, 1, 15)
STEP = Date(2028, 1, 15)
INDEX = "USD.SOFR.1D"
KEY = CurveKey.parse(INDEX)
TERMS = dict(
    effective=START,
    maturity=Date(2031, 1, 15),
    currency="USD",
    payment_frequency=Frequency.Quarterly,
    day_count_method=DayCountMethod.Actual360,
)


def _coupons() -> CouponSchedule:
    return CouponSchedule((CouponEvent(START, FixedCoupon(0.04)), CouponEvent(STEP, FixedCoupon(0.05))))


def _balances() -> NotionalSchedule:
    return NotionalSchedule((NotionalEvent(STEP, 750_000),))


def _same_contract(expected: CommonInstrument, actual: Leg | CommonInstrument) -> None:
    """Compare persisted contract terms outside the timed loop."""
    if isinstance(actual, Leg):
        actual = actual.to_common_instrument()
    assert actual.serialize() == expected.serialize()


def _validated(leg: Leg) -> Leg:
    """Time the complete validation a product would request before compilation."""
    leg.validate()
    return leg


class TestLegConstruction(PerformanceTest):
    def test_construction(self) -> None:
        suite = BenchmarkSuite(
            "leg_construction", f"{__package__}.expects.leg_construction", expects_dir_for(__package__)
        )
        cases = [
            (
                "Fixed bullet",
                lambda: CommonInstrument(**TERMS, notional=1e6, coupon_type=CouponType.Fixed, coupon_rate=0.04),
                lambda principal=None: Leg(**TERMS, coupon=FixedCoupon(0.04), principal=principal or Principal(1e6)),
            ),
            (
                "Compounded SOFR",
                lambda: CommonInstrument(
                    **TERMS,
                    notional=1e6,
                    coupon_type=CouponType.GeometricAveraged,
                    coupon_rate=None,
                    rate_index=INDEX,
                    spread=0.001,
                    reset_frequency=Frequency.Daily,
                ),
                lambda principal=None: Leg(
                    **TERMS,
                    principal=principal or Principal(1e6),
                    coupon=FloatingCoupon(KEY, rate_kind=RateKind.Compounded, spread=0.001),
                    observation=ObservationConvention(reset_frequency=Frequency.Daily),
                ),
            ),
            (
                "Straight-line amortization",
                lambda: CommonInstrument(
                    **TERMS,
                    notional=1e6,
                    coupon_type=CouponType.Fixed,
                    coupon_rate=0.04,
                    amortization=AmortizationType.StraightLine,
                    principal_frequency=Frequency.Annually,
                ),
                lambda principal=None: Leg(
                    **TERMS,
                    coupon=FixedCoupon(0.04),
                    principal=principal
                    or Principal(
                        1e6, amortization=Amortization(AmortizationType.StraightLine, frequency=Frequency.Annually)
                    ),
                ),
            ),
            (
                "Dated coupons and balances",
                lambda: CommonInstrument(
                    **TERMS,
                    notional=1e6,
                    coupon_schedule=legacy.CouponSchedule(
                        [legacy.FixedCouponEvent(START, 0.04), legacy.FixedCouponEvent(STEP, 0.05)]
                    ),
                    notional_schedule=legacy.NotionalSchedule([legacy.NotionalEvent(STEP, 750_000)]),
                ),
                lambda principal=None: Leg(
                    **TERMS, coupon=_coupons(), principal=principal or Principal(1e6, amortization=_balances())
                ),
            ),
        ]
        for label, baseline, composed in cases:
            shared = composed().principal
            suite.run(
                Benchmark(label, "CommonInstrument", baseline, reps=2_000, compare=_same_contract)
                .add("Leg", composed)
                .add("Leg, shared principal", lambda make=composed, p=shared: make(p))
                .add("Leg + validation", lambda make=composed: _validated(make()))
                .add("Leg + adapter", lambda make=composed: make().to_common_instrument())
            )
        suite.finish()
