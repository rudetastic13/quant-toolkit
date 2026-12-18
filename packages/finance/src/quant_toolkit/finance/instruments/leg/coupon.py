"""Coupon rules shared by flat legs and explicitly dated events."""

from dataclasses import KW_ONLY, dataclass
from typing import ClassVar

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.instruments.enums import MarginTreatment, RateKind
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category

from ._validation import finite_amount


@serializable("FixedCoupon")
@dataclass(frozen=True)
class FixedCoupon(CommonObject):
    """A fixed annual decimal rate, including zero or a negative rate.

    Parameters
    ----------
    rate : float
        Contract rate, e.g. 0.04 for 4%. The rate kind follows from the class.
    """

    rate: float
    rate_kind: ClassVar[RateKind] = RateKind.Fixed

    def _validate_impl(self, result: ValidationResult) -> None:
        if not finite_amount(self.rate):
            result.add_failure("fixed rate must be finite", path="rate", category=Category.InvalidCoupon)


@serializable("FloatingCoupon")
@dataclass(frozen=True)
class FloatingCoupon(CommonObject):
    """Index-linked rate for one or more coupon periods.

    Parameters
    ----------
    rate_index : CurveKey
        Projection key with tenor, e.g. CurveKey.projection("USD", "SOFR").
    rate_kind : RateKind
        Single fixing (Float), compounded observations or arithmetic average.
    spread, index_floor, floor, cap : float, optional
        Annual decimal rates. The index floor applies before adding the spread.
        Floor and cap bound the coupon. None leaves that side unrestricted.
    margin_treatment : MarginTreatment
        Treatment of the spread when combining multiple observations.
        Single-fixing coupons use the default.
    """

    rate_index: CurveKey
    _: KW_ONLY
    rate_kind: RateKind = RateKind.Float
    spread: float = 0.0
    index_floor: float | None = None
    floor: float | None = None
    cap: float | None = None
    margin_treatment: MarginTreatment = MarginTreatment.Inclusive

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.rate_index, CurveKey) or not self.rate_index.is_projection:
            result.add_failure(
                "rate_index must be a projection CurveKey", path="rate_index", category=Category.InvalidProjection
            )
        if not isinstance(self.rate_kind, RateKind) or not self.rate_kind.is_floating:
            result.add_failure(
                "rate_kind must be Float, Compounded or Averaged", path="rate_kind", category=Category.InvalidCoupon
            )
        if not isinstance(self.margin_treatment, MarginTreatment):
            result.add_failure("expected a MarginTreatment", path="margin_treatment", category=Category.InvalidCoupon)
        elif self.rate_kind is RateKind.Float and self.margin_treatment is not MarginTreatment.Inclusive:
            result.add_failure(
                "exclusive margin treatment requires multiple observations",
                path="margin_treatment",
                category=Category.InvalidCoupon,
            )
        if not finite_amount(self.spread):
            result.add_failure("spread must be finite", path="spread", category=Category.InvalidCoupon)
        for name in ("index_floor", "floor", "cap"):
            bound = getattr(self, name)
            if bound is not None and not finite_amount(bound):
                result.add_failure(f"{name} must be finite", path=name, category=Category.InvalidCoupon)
        if finite_amount(self.cap) and finite_amount(self.floor) and self.cap < self.floor:
            result.add_failure("cap is below floor", path="cap", category=Category.InvalidCoupon)


Coupon = FixedCoupon | FloatingCoupon
