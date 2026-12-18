"""Authored dates and terms. Payment and observation grids are generated separately."""

from dataclasses import dataclass

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.dates import Date

from ._validation import finite_amount
from .coupon import Coupon


@serializable("leg.CouponEvent")
@dataclass(frozen=True)
class CouponEvent(CommonObject):
    """Apply a coupon from start_date until the next event or maturity."""

    start_date: Date
    coupon: Coupon

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if not isinstance(self.start_date, Date):
            result.add_failure("coupon start_date must be a Date")
        if not isinstance(self.coupon, Coupon):
            result.add_failure("expected a FixedCoupon or FloatingCoupon")
        else:
            result.validate_child("coupon", self.coupon)
        return result


@serializable("leg.NotionalEvent")
@dataclass(frozen=True)
class NotionalEvent(CommonObject):
    """Outstanding unsigned balance from the accrual period starting on start_date."""

    start_date: Date
    notional: float

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if not isinstance(self.start_date, Date):
            result.add_failure("notional start_date must be a Date")
        if not finite_amount(self.notional) or self.notional < 0:
            result.add_failure("scheduled balance must be finite and nonnegative")
        return result


def _check_events(
    result: ValidationResult,
    events: tuple[CouponEvent, ...] | tuple[NotionalEvent, ...],
    event_type: type[CouponEvent] | type[NotionalEvent],
) -> None:
    """Check the authored order without sorting away duplicate or inverted dates."""
    if not isinstance(events, tuple) or not events:
        result.add_failure(f"expected a nonempty tuple of {event_type.__name__} objects")
        if not isinstance(events, list):
            return
    previous = None
    for index, event in enumerate(events):
        path = f"events[{index}]"
        if not isinstance(event, event_type):
            result.add_failure(f"{path} must be a {event_type.__name__}")
            continue
        result.validate_child(path, event)
        if not isinstance(event.start_date, Date):
            continue
        if previous is not None and event.start_date <= previous:
            result.add_failure(f"{path} dates must be strictly increasing")
        previous = event.start_date


@serializable("leg.CouponSchedule")
@dataclass(frozen=True)
class CouponSchedule(CommonObject):
    """Ordered coupon changes with explicit dates that stay anchored on a leg edit."""

    events: tuple[CouponEvent, ...]

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        _check_events(result, self.events, CouponEvent)
        return result


@serializable("leg.NotionalSchedule")
@dataclass(frozen=True)
class NotionalSchedule(CommonObject):
    """Explicit balances replacing generated amortization from the first event onward."""

    events: tuple[NotionalEvent, ...]

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        _check_events(result, self.events, NotionalEvent)
        return result
