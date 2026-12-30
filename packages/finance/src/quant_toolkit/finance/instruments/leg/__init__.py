"""Serializable terms for an unsigned leg with explicit, composable validation."""

from quant_toolkit.finance.instruments.enums import RateKind

from .amortization import Amortization
from .coupon import Coupon, CouponRow, FixedCoupon, FloatingCoupon
from .leg import Leg
from .observation import ObservationConvention
from .payment import PaymentConvention
from .principal import Principal
from .schedules import CouponEvent, CouponSchedule, NotionalEvent, NotionalSchedule

__all__ = [
    "Amortization",
    "Coupon",
    "CouponEvent",
    "CouponRow",
    "CouponSchedule",
    "FixedCoupon",
    "FloatingCoupon",
    "Leg",
    "NotionalEvent",
    "NotionalSchedule",
    "ObservationConvention",
    "PaymentConvention",
    "Principal",
    "RateKind",
]
