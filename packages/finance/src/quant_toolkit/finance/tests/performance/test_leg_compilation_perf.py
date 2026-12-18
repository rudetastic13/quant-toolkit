"""Measure leg construction through compilation on the legacy, adapter and direct paths.

Run this file with ``python -m pytest --no-cov -s``. Each call builds the contract,
lowers it to ``LegSpec`` (payment and observation grids, coupon terms, balances and
principal flows) and assembles ``KernelInputs``. Market binding and pricing are
excluded. Every contender must reproduce the legacy columns exactly. The direct path
validates the leg; ``CommonInstrument`` validates on creation.
"""

from dataclasses import fields

import numpy as np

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
    NotionalEvent,
    NotionalSchedule,
    ObservationConvention,
    Principal,
    RateKind,
)
from quant_toolkit.finance.pricing.kernels import KernelInputs, compile_portfolio
from quant_toolkit.finance.pricing.pricers.legs import leg_spec

START = Date(2026, 1, 15)
STEP = Date(2028, 1, 15)
INDEX = "USD.SOFR.1D"
KEY = CurveKey.parse(INDEX)
FUNDING = "USD.STDCSA"
BOOK_SIZE = 50
TERMS = dict(
    effective=START,
    maturity=Date(2031, 1, 15),
    currency="USD",
    payment_frequency=Frequency.Quarterly,
    day_count_method=DayCountMethod.Actual360,
)


def _same_inputs(expected: KernelInputs, actual: KernelInputs) -> None:
    """Exact column parity, checked outside the timed loop."""
    for field in fields(KernelInputs):
        np.testing.assert_array_equal(getattr(actual, field.name), getattr(expected, field.name), err_msg=field.name)


def _compile(contracts) -> KernelInputs:
    return compile_portfolio(
        [leg_spec(contract, (-1.0) ** i, FUNDING, INDEX, i // 2) for i, contract in enumerate(contracts)]
    )


def _legacy_fixed(rate: float = 0.04) -> CommonInstrument:
    return CommonInstrument(**TERMS, notional=1e6, coupon_type=CouponType.Fixed, coupon_rate=rate)


def _legacy_compounded() -> CommonInstrument:
    return CommonInstrument(
        **TERMS,
        notional=1e6,
        coupon_type=CouponType.GeometricAveraged,
        coupon_rate=None,
        rate_index=INDEX,
        spread=0.001,
        reset_frequency=Frequency.Daily,
    )


def _fixed(rate: float = 0.04) -> Leg:
    return Leg(**TERMS, coupon=FixedCoupon(rate), principal=Principal(1e6))


def _compounded() -> Leg:
    return Leg(
        **TERMS,
        principal=Principal(1e6),
        coupon=FloatingCoupon(KEY, rate_kind=RateKind.Compounded, spread=0.001),
        observation=ObservationConvention(reset_frequency=Frequency.Daily),
    )


class TestLegCompilation(PerformanceTest):
    def test_construction_through_compilation(self) -> None:
        suite = BenchmarkSuite(
            "leg_compilation", f"{__package__}.expects.leg_compilation", expects_dir_for(__package__)
        )
        cases = [
            ("Fixed bullet", _legacy_fixed, _fixed),
            ("Compounded SOFR", _legacy_compounded, _compounded),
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
                lambda: Leg(
                    **TERMS,
                    coupon=FixedCoupon(0.04),
                    principal=Principal(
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
                lambda: Leg(
                    **TERMS,
                    coupon=CouponSchedule(
                        (CouponEvent(START, FixedCoupon(0.04)), CouponEvent(STEP, FixedCoupon(0.05)))
                    ),
                    principal=Principal(1e6, amortization=NotionalSchedule((NotionalEvent(STEP, 750_000),))),
                ),
            ),
        ]
        for label, baseline, composed in cases:
            suite.run(
                Benchmark(
                    label, "CommonInstrument", lambda make=baseline: _compile([make()]), reps=200, compare=_same_inputs
                )
                .add("Leg + adapter", lambda make=composed: _compile([make().to_common_instrument()]))
                .add("Leg direct", lambda make=composed: _compile([make()]))
            )

        rates = 0.03 + 0.0001 * np.arange(BOOK_SIZE)
        suite.run(
            Benchmark(
                f"Book of {BOOK_SIZE} fixed vs compounded swaps",
                "CommonInstrument",
                lambda: _compile([leg for rate in rates for leg in (_legacy_fixed(rate), _legacy_compounded())]),
                reps=5,
                compare=_same_inputs,
            )
            .add(
                "Leg + adapter",
                lambda: _compile(
                    [leg.to_common_instrument() for rate in rates for leg in (_fixed(rate), _compounded())]
                ),
            )
            .add("Leg direct", lambda: _compile([leg for rate in rates for leg in (_fixed(rate), _compounded())]))
        )
        suite.finish()
