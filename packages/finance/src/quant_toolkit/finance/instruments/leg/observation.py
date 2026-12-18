"""Reset and fixing rules shared by floating coupons on a leg."""

from dataclasses import dataclass

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.dates import Frequency, Term
from quant_toolkit.finance.dates.enums import FixingType
from quant_toolkit.finance.dates.term import TermType
from quant_toolkit.finance.instruments.schedules.observation import LookbackStyle
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category


@serializable("ObservationConvention")
@dataclass(frozen=True, kw_only=True)
class ObservationConvention(CommonObject):
    """Reset and fixing conventions shared by all floating periods.

    Single fixings default to the coupon frequency. Aggregation requires an
    explicit reset frequency, daily for overnight indices. Lookback and lockout
    are nonnegative business-day terms. The existing schedule builder chooses
    the lookback style from the reset grid when the style is omitted.
    """

    reset_frequency: Frequency | None = None
    fixing_type: FixingType = FixingType.Arrears
    calendar: str | None = None
    lookback: Term | None = None
    lockout: Term | None = None
    lookback_style: LookbackStyle | None = None

    def _validate_impl(self, result: ValidationResult) -> None:
        if self.reset_frequency is not None and not isinstance(self.reset_frequency, Frequency):
            result.add_failure(
                "expected a reset frequency", path="reset_frequency", category=Category.InvalidProjection
            )
        if not isinstance(self.fixing_type, FixingType):
            result.add_failure("expected a FixingType", path="fixing_type", category=Category.InvalidProjection)
        if self.calendar is not None and (not isinstance(self.calendar, str) or not self.calendar.strip()):
            result.add_failure("expected a fixing calendar name", path="calendar", category=Category.InvalidProjection)
        if self.lookback_style is not None and not isinstance(self.lookback_style, LookbackStyle):
            result.add_failure("expected a LookbackStyle", path="lookback_style", category=Category.InvalidProjection)
        for name in ("lookback", "lockout"):
            term = getattr(self, name)
            if term is not None and (
                not isinstance(term, Term)
                or term.shape
                or term.term_type != TermType.BusinessDays
                or term.term_length < 0
            ):
                result.add_failure(
                    f"{name} must be a nonnegative business-day term", path=name, category=Category.InvalidProjection
                )
