"""Measure leg construction, explicit validation and the path through compilation.

Run this file with ``python -m pytest --no-cov -s``. Each call builds the contract and its
coupon terms from shared scalar inputs. Only the shared principal case reuses the
amortization rule or notional schedule. The base case is plain construction, which defers
validation. "Through compilation" adds validation, lowering to ``LegSpec`` (payment and
observation grids, coupon terms, balances, principal flows) and assembling ``KernelInputs``.
Market binding and pricing are excluded.
"""

from quant_toolkit.common.testing import PerformanceTest
from quant_toolkit.common.testing.benchmark import Benchmark, BenchmarkSuite, expects_dir_for
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments import AmortizationType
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
from quant_toolkit.finance.pricing.kernels import compile_portfolio
from quant_toolkit.finance.pricing.pricers.legs import leg_spec

START = Date(2026, 1, 15)
STEP = Date(2028, 1, 15)
INDEX = "USD.SOFR.1D"
KEY = CurveKey.parse(INDEX)
TERMS = dict(
    effective=START,
    maturity=Date(2031, 1, 15),
    currency="USD",
    payment=PaymentConvention(
        payment_frequency=Frequency.Quarterly,
        day_count_method=DayCountMethod.Actual360,
    ),
)


def _validated(leg: Leg) -> Leg:
    """Time the complete validation a product performs before compilation."""
    leg.validate()
    return leg


def _compiled(leg: Leg):
    """Validate, lower and assemble, as a product's first pricing call does."""
    leg.validate()
    return compile_portfolio([leg_spec(leg, 1.0, "USD.STDCSA", INDEX, 0)])


class TestLegConstruction(PerformanceTest):
    def test_construction(self) -> None:
        suite = BenchmarkSuite(
            "leg_construction", f"{__package__}.expects.leg_construction", expects_dir_for(__package__)
        )
        cases = [
            (
                "Fixed bullet",
                lambda principal=None: Leg(**TERMS, coupon=FixedCoupon(0.04), principal=principal or Principal(1e6)),
            ),
            (
                "Compounded SOFR",
                lambda principal=None: Leg(
                    **TERMS,
                    principal=principal or Principal(1e6),
                    coupon=FloatingCoupon(KEY, rate_kind=RateKind.Compounded, spread=0.001),
                    observation=ObservationConvention(reset_frequency=Frequency.Daily),
                ),
            ),
            (
                "Straight-line amortization",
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
                lambda principal=None: Leg(
                    **TERMS,
                    coupon=CouponSchedule(
                        (CouponEvent(START, FixedCoupon(0.04)), CouponEvent(STEP, FixedCoupon(0.05)))
                    ),
                    principal=principal
                    or Principal(1e6, amortization=NotionalSchedule((NotionalEvent(STEP, 750_000),))),
                ),
            ),
        ]
        for label, make in cases:
            shared = make().principal
            suite.run(
                Benchmark(label, "Leg", make, reps=2_000, compare=None)
                .add("Leg, shared principal", lambda make=make, p=shared: make(p))
                .add("Leg + validation", lambda make=make: _validated(make()))
                .add("Leg through compilation", lambda make=make: _compiled(make()))
            )
        suite.finish()
