"""Domain categories for filtering instrument findings independently of severity."""

from enum import StrEnum


class InstrumentValidationType(StrEnum):
    """Contractual area affected by a validation message."""

    InvalidSchedule = "invalid_schedule"
    InvalidProjection = "invalid_projection"
    InvalidCoupon = "invalid_coupon"
    InvalidPrincipal = "invalid_principal"
    InvalidPairing = "invalid_pairing"
