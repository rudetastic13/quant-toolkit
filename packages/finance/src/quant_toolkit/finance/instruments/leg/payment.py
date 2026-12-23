"""Accrual grid and payment conventions for an unsigned leg."""

from dataclasses import dataclass

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.dates import BDC, DayCountMethod, Direction, Frequency, Roll, Term
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category


@serializable("PaymentConvention")
@dataclass(frozen=True, kw_only=True)
class PaymentConvention(CommonObject):
    """Accrue on adjusted boundaries and settle from the adjusted accrual end.

    Omitted payment calendar and BDC inherit their accrual equivalents independently.
    Apply the delay after rolling the payment date, using the payment calendar.
    """

    payment_frequency: Frequency
    day_count_method: DayCountMethod
    accrual_calendar: str = "no_holidays"
    bdc_accrual: BDC = BDC.NoAdjustment
    payment_calendar: str | None = None
    bdc_pay: BDC | None = None
    roll_convention: Roll = Roll.Empty
    direction: Direction | None = None
    payment_delay: Term | None = None

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.day_count_method, DayCountMethod) or self.day_count_method is DayCountMethod.Unused:
            result.add_failure(
                "a day count method is required", path="day_count_method", category=Category.InvalidSchedule
            )
        if not isinstance(self.payment_frequency, Frequency):
            result.add_failure(
                "a payment frequency is required", path="payment_frequency", category=Category.InvalidSchedule
            )
        if not isinstance(self.bdc_accrual, BDC):
            result.add_failure(
                "expected a business day convention", path="bdc_accrual", category=Category.InvalidSchedule
            )
        if not isinstance(self.roll_convention, Roll):
            result.add_failure("expected a roll convention", path="roll_convention", category=Category.InvalidSchedule)
        if self.direction is not None and not isinstance(self.direction, Direction):
            result.add_failure("expected a schedule direction", path="direction", category=Category.InvalidSchedule)
        if not isinstance(self.accrual_calendar, str) or not self.accrual_calendar.strip():
            result.add_failure(
                "accrual_calendar must name a calendar", path="accrual_calendar", category=Category.InvalidSchedule
            )
        delay = self.payment_delay
        if delay is not None and (not isinstance(delay, Term) or delay.shape or delay.term_length < 0):
            result.add_failure(
                "payment_delay must be a nonnegative scalar Term",
                path="payment_delay",
                category=Category.InvalidSchedule,
            )

        if self.payment_calendar is not None and (
            not isinstance(self.payment_calendar, str) or not self.payment_calendar.strip()
        ):
            result.add_failure(
                "payment_calendar must name a calendar", path="payment_calendar", category=Category.InvalidSchedule
            )
        if self.bdc_pay is not None and not isinstance(self.bdc_pay, BDC):
            result.add_failure("expected a business day convention", path="bdc_pay", category=Category.InvalidSchedule)
