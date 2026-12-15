"""Compare fresh leg construction with and without adapting to today's pricers.

Run this file with ``python -m pytest --no-cov -s``. Each call builds the
contract and its coupon terms from shared scalar inputs. Only the shared
principal case reuses the amortization rule or notional schedule. The
benchmark excludes payment grid generation, market binding and pricing.
"""

from quant_toolkit.common.testing import PerformanceTest
from quant_toolkit.common.testing.benchmark import Benchmark, BenchmarkSuite, expects_dir_for
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments import AmortizationType, CommonInstrument, CouponType
from quant_toolkit.finance.instruments.leg import (
    Amortization,
    FixedCoupon,
    FloatingCoupon,
    Leg,
    ObservationConvention,
    Principal,
)
from quant_toolkit.finance.instruments.schedules import (
    CouponSchedule,
    FixedCouponEvent,
    NotionalEvent,
    NotionalSchedule,
)

START = Date(2026, 1, 15)
STEP = Date(2028, 1, 15)
INDEX = "USD.SOFR.1D"
TERMS = dict(
    effective=START,
    maturity=Date(2031, 1, 15),
    currency="USD",
    payment_frequency=Frequency.Quarterly,
    day_count_method=DayCountMethod.Actual360,
)


def _coupons() -> CouponSchedule:
    return CouponSchedule(events=[FixedCouponEvent(START, 0.04), FixedCouponEvent(STEP, 0.05)])


def _balances() -> NotionalSchedule:
    return NotionalSchedule(events=[NotionalEvent(STEP, 750_000)])


def _same_contract(expected: CommonInstrument, actual: Leg | CommonInstrument) -> None:
    """Compare persisted contract terms outside the timed loop."""
    if isinstance(actual, Leg):
        actual = actual.to_common_instrument()
    assert actual.serialize() == expected.serialize()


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
                    coupon=FloatingCoupon(INDEX, coupon_type=CouponType.GeometricAveraged, spread=0.001),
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
                    **TERMS, notional=1e6, coupon_schedule=_coupons(), notional_schedule=_balances()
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
                .add("Leg + adapter", lambda make=composed: make().to_common_instrument())
            )
        suite.finish()
