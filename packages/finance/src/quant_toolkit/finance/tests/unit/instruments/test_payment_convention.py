"""Independent accrual, settlement, fixing and funding rules."""

from dataclasses import replace

import numpy as np
import pytest

from quant_toolkit.common.object import ValidationException
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Direction, Frequency, Term
from quant_toolkit.finance.instruments.leg import (
    CouponEvent,
    CouponSchedule,
    FixedCoupon,
    Leg,
    NotionalEvent,
    NotionalSchedule,
    PaymentConvention,
    Principal,
)
from quant_toolkit.finance.instruments.schedules import build_leg_schedules, build_payment_schedule, observation_offsets
from quant_toolkit.finance.pricing.calibration import swap_helper
from quant_toolkit.finance.pricing.pricers.legs import LegPricer, leg_spec

pytestmark = pytest.mark.unit

START = Date(2024, 12, 16)
SUNDAY = Date(2025, 3, 16)
END = Date(2025, 6, 16)
ACT360 = DayCountMethod.Actual360
PAYMENT = PaymentConvention(
    payment_frequency=Frequency.Quarterly,
    day_count_method=ACT360,
    accrual_calendar="all_days",
    payment_calendar="no_holidays",
    bdc_pay=BDC.Following,
)


def test_events_follow_accruals_and_cash_follows_payment_calendar() -> None:
    leg = Leg(
        effective=START,
        maturity=END,
        currency="USD",
        principal=Principal(100, amortization=NotionalSchedule((NotionalEvent(SUNDAY, 70),))),
        payment=replace(PAYMENT, payment_delay=Term.from_str("2BD")),
        coupon=CouponSchedule((CouponEvent(START, FixedCoupon(0.03)), CouponEvent(SUNDAY, FixedCoupon(0.04)))),
    )
    leg.validate()
    spec = leg_spec(leg, 1.0, leg.discount_curve_name(), None, 0)
    grid = spec.payment_schedule
    np.testing.assert_array_equal(grid.accrual_ends, [SUNDAY.to_numpy(), END.to_numpy()])
    np.testing.assert_array_equal(grid.period_fracs, [90 / 360, 92 / 360])
    np.testing.assert_array_equal(grid.payment_dates, np.array(["2025-03-19", "2025-06-18"], dtype="datetime64[D]"))
    np.testing.assert_array_equal(spec.notional, [100, 70])
    np.testing.assert_array_equal(spec.coupon.fixed_rate, [0.03, 0.04])


def test_payment_anchor_is_adjusted_accrual_end() -> None:
    grid = build_payment_schedule(
        START,
        END,
        Frequency.Quarterly,
        ACT360,
        BDC.Preceding,
        "no_holidays",
        payment_calendar="us_fed",
        bdc_pay=BDC.Following,
    )
    assert grid.accrual_ends[0] == grid.payment_dates[0] == np.datetime64("2025-03-14")


def test_aligned_fixing_window_observes_its_own_calendar() -> None:
    grid, obs = build_leg_schedules(
        START,
        END,
        Frequency.Quarterly,
        ACT360,
        BDC.Following,
        "all_days",
        observation_calendar="no_holidays",
        payment_calendar="all_days",
    )
    assert grid.payment_dates[0] == grid.accrual_ends[0] == SUNDAY.to_numpy()
    assert obs.fixing_ends[0] == obs.fixing_starts[1] == np.datetime64("2025-03-17")


@pytest.mark.parametrize(
    ("first", "last", "direction", "expected", "stubs"),
    [
        (None, None, None, [2, 5, 8], [False, False, False]),
        (None, None, Direction.Forward, [4, 7, 8], [False, False, False]),
        (2, None, None, [2, 5, 8], [True, False, False]),
        (3, None, None, [3, 6, 8], [True, False, False]),
        (None, 7, None, [4, 7, 8], [False, False, True]),
        (3, 6, None, [3, 6, 8], [True, False, True]),
        (1, 7, None, [4, 7, 8], [False, False, True]),
    ],
)
def test_direction_and_explicit_stub_flags(first, last, direction, expected, stubs) -> None:
    grid = build_payment_schedule(
        Date(2025, 1, 15),
        Date(2025, 8, 15),
        Frequency.Quarterly,
        ACT360,
        BDC.NoAdjustment,
        "all_days",
        first_regular=Date(2025, first, 15) if first else None,
        last_regular=Date(2025, last, 15) if last else None,
        direction=direction,
    )
    np.testing.assert_array_equal(grid.accrual_ends, [Date(2025, month, 15).to_numpy() for month in expected])
    assert grid.is_stub.dtype == np.bool_
    np.testing.assert_array_equal(grid.is_stub, stubs)


def test_collapsed_front_stub_is_removed_from_all_arrays() -> None:
    grid, obs = build_leg_schedules(
        SUNDAY,
        Date(2025, 6, 20),
        Frequency.Quarterly,
        ACT360,
        BDC.Following,
        "no_holidays",
        first_regular=Date(2025, 3, 17),
        last_regular=Date(2025, 6, 17),
        build_observations=True,
        reset_frequency=Frequency.Daily,
    )
    np.testing.assert_array_equal(grid.is_stub, [False, True])
    assert (
        grid.n_periods
        == len(grid.payment_dates)
        == len(grid.period_fracs)
        == len(observation_offsets(grid.accrual_starts, obs.interest_starts))
        == 2
    )
    assert grid.accrual_starts[0] == np.datetime64("2025-03-17")


def test_collapsed_back_stub_is_removed() -> None:
    grid = build_payment_schedule(
        Date(2024, 12, 15),
        SUNDAY,
        Frequency.Quarterly,
        ACT360,
        BDC.Following,
        "no_holidays",
        last_regular=Date(2025, 3, 15),
    )
    np.testing.assert_array_equal(grid.is_stub, [False])
    assert grid.accrual_ends[0] == np.datetime64("2025-03-17")


def test_single_payment_cannot_have_an_interior_stub_boundary() -> None:
    with pytest.raises(ValueError, match="single payment"):
        build_payment_schedule(START, END, Frequency.Once, ACT360, BDC.NoAdjustment, "all_days", first_regular=SUNDAY)


def test_entirely_collapsed_schedule_fails() -> None:
    with pytest.raises(ValueError, match="at least one period"):
        build_payment_schedule(SUNDAY, Date(2025, 3, 17), Frequency.Once, ACT360, BDC.Following, "no_holidays")


def test_funding_override_matches_calibration() -> None:
    helper = swap_helper(rate=0.04, as_of=START, funding_id="UST")
    swap = helper.swap
    assert helper.discount_keys == ("USD.UST",)
    helper.swap = swap.replace(fixed_leg=swap.fixed_leg.replace(funding_id="STDCSA"))
    assert helper.discount_keys == ("USD.STDCSA", "USD.UST")
    priced = LegPricer().compile([helper.swap]).inputs
    calibrated = helper.program.inputs
    for inputs in (priced, calibrated):
        ids = inputs.discount_curve[inputs.leg_offsets]
        assert tuple(inputs.curve_names[i] for i in ids) == helper.discount_keys
    with pytest.raises(ValidationException):
        swap.fixed_leg.replace(funding_id="USD.UST").validate()


@pytest.mark.parametrize(
    "changes",
    [{"accrual_calendar": ""}, {"payment_calendar": " "}, {"bdc_pay": "F"}, {"bdc_accrual": None}, {"direction": 0}],
)
def test_invalid_payment_convention(changes) -> None:
    with pytest.raises(ValidationException):
        replace(PAYMENT, **changes).validate()
