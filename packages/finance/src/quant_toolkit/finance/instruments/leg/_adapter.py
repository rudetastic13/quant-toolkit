"""Temporary conversion from composed terms to the existing product and pricing API."""

from typing import TYPE_CHECKING

from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments import schedules as legacy
from quant_toolkit.finance.instruments.common_instrument import CommonInstrument
from quant_toolkit.finance.instruments.enums import CouponType, MarginTreatment, RateKind

from .amortization import Amortization
from .coupon import Coupon, FixedCoupon, FloatingCoupon
from .schedules import CouponSchedule

if TYPE_CHECKING:
    from .leg import Leg


_LEGACY_KIND = {
    RateKind.Float: CouponType.Floating,
    RateKind.Averaged: CouponType.ArithmeticAveraged,
    RateKind.Compounded: CouponType.GeometricAveraged,
}


def _floating_terms(coupon: FloatingCoupon) -> dict:
    """Translate a typed index only at the string-based legacy boundary."""
    return dict(
        coupon_type=_LEGACY_KIND[coupon.rate_kind],
        rate_index=str(coupon.rate_index),
        spread=coupon.spread,
        index_floor=coupon.index_floor,
        floor=coupon.floor,
        cap=coupon.cap,
    )


def _event(start: Date, coupon: Coupon) -> legacy.CouponEvent:
    """Retain margin treatment, which the legacy flat constructor cannot express."""
    if isinstance(coupon, FixedCoupon):
        return legacy.FixedCouponEvent(start, coupon.rate)
    return legacy.CouponEvent.from_dict(
        dict(start_date=start, margin_treatment=coupon.margin_treatment, **_floating_terms(coupon))
    )


def to_common_instrument(leg: "Leg") -> CommonInstrument:
    """Build a fresh legacy contract, preserving flat and explicitly dated terms."""
    coupon = leg.coupon
    if isinstance(coupon, FixedCoupon):
        coupon_terms = dict(coupon_type=CouponType.Fixed, coupon_rate=coupon.rate)
    elif isinstance(coupon, FloatingCoupon) and coupon.margin_treatment is MarginTreatment.Inclusive:
        coupon_terms = dict(coupon_rate=None, **_floating_terms(coupon))
    else:
        if isinstance(coupon, CouponSchedule):
            events = [_event(event.start_date, event.coupon) for event in coupon.events]
        else:
            events = [_event(leg.effective, coupon)]
        key = leg.rate_index
        coupon_terms = dict(coupon_schedule=legacy.CouponSchedule(events), rate_index=str(key) if key else None)

    rule = leg.principal.amortization
    if isinstance(rule, Amortization):
        balance_terms = dict(
            amortization=rule.method,
            amort_start=rule.start,
            amort_end=rule.end,
            amortization_term=rule.term,
            principal_frequency=rule.frequency,
        )
    else:
        balances = [legacy.NotionalEvent(event.start_date, event.notional) for event in rule.events]
        balance_terms = dict(notional_schedule=legacy.NotionalSchedule(balances))

    return CommonInstrument(
        effective=leg.effective,
        maturity=leg.maturity,
        currency=leg.currency,
        notional=leg.notional,
        payment_frequency=leg.payment_frequency,
        day_count_method=leg.day_count_method,
        business_day_convention=leg.business_day_convention,
        roll_convention=leg.roll_convention,
        direction=leg.direction,
        pay_calendar=leg.pay_calendar,
        payment_delay=leg.payment_delay,
        first_regular_accrual_date=leg.first_regular_accrual_date,
        last_regular_accrual_date=leg.last_regular_accrual_date,
        principal_exchange=leg.principal.exchange,
        reset_frequency=leg.observation.reset_frequency if coupon_terms.get("rate_index") else None,
        fixing_type=leg.observation.fixing_type,
        rate_calendar=leg.observation.calendar,
        rate_lookback=leg.observation.lookback,
        rate_lockout=leg.observation.lockout,
        lookback_style=leg.observation.lookback_style,
        **coupon_terms,
        **balance_terms,
    )
