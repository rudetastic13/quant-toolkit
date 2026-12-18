"""Authored dates and terms. Payment and observation grids are generated separately."""

from dataclasses import dataclass

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category

from ._validation import finite_amount
from .coupon import Coupon


@serializable("leg.CouponEvent")
@dataclass(frozen=True)
class CouponEvent(CommonObject):
    """Apply a coupon from start_date until the next event or maturity."""

    start_date: Date
    coupon: Coupon

    def _validation_components(self) -> dict[str, object]:
        return {"coupon": self.coupon}

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.start_date, Date):
            result.add_failure("coupon start_date must be a Date", path="start_date", category=Category.InvalidSchedule)
        if not isinstance(self.coupon, Coupon):
            result.add_failure(
                "expected a FixedCoupon or FloatingCoupon", path="coupon", category=Category.InvalidCoupon
            )


@serializable("leg.NotionalEvent")
@dataclass(frozen=True)
class NotionalEvent(CommonObject):
    """Outstanding unsigned balance from the accrual period starting on start_date."""

    start_date: Date
    notional: float

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.start_date, Date):
            result.add_failure(
                "notional start_date must be a Date", path="start_date", category=Category.InvalidSchedule
            )
        if not finite_amount(self.notional) or self.notional < 0:
            result.add_failure(
                "scheduled balance must be finite and nonnegative", path="notional", category=Category.InvalidPrincipal
            )


def _check_events(
    result: ValidationResult,
    events: tuple[CouponEvent, ...] | tuple[NotionalEvent, ...],
    event_type: type[CouponEvent] | type[NotionalEvent],
) -> None:
    """Check the authored order without sorting away duplicate or inverted dates."""
    if not isinstance(events, tuple) or not events:
        result.add_failure(
            f"expected a nonempty tuple of {event_type.__name__} objects",
            path="events",
            category=Category.InvalidSchedule,
        )
        if not isinstance(events, list):
            return
    previous = None
    for index, event in enumerate(events):
        if not isinstance(event, event_type):
            result.add_failure(
                f"expected a {event_type.__name__}", path=f"events[{index}]", category=Category.InvalidSchedule
            )
            continue
        if not isinstance(event.start_date, Date):
            continue
        if previous is not None and event.start_date <= previous:
            result.add_failure(
                "event dates must be strictly increasing",
                path=f"events[{index}].start_date",
                category=Category.InvalidSchedule,
            )
        previous = event.start_date


@serializable("leg.CouponSchedule")
@dataclass(frozen=True)
class CouponSchedule(CommonObject):
    """Ordered coupon changes with explicit dates that stay anchored on a leg edit."""

    events: tuple[CouponEvent, ...]

    def _validation_components(self) -> dict[str, object]:
        return {"events": self.events}

    def _validate_impl(self, result: ValidationResult) -> None:
        _check_events(result, self.events, CouponEvent)


@serializable("leg.NotionalSchedule")
@dataclass(frozen=True)
class NotionalSchedule(CommonObject):
    """Explicit balances replacing generated amortization from the first event onward."""

    events: tuple[NotionalEvent, ...]

    def _validation_components(self) -> dict[str, object]:
        return {"events": self.events}

    def _validate_impl(self, result: ValidationResult) -> None:
        _check_events(result, self.events, NotionalEvent)
