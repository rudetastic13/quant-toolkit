"""Contractual sizing and timing of scheduled principal repayments."""

from dataclasses import KW_ONLY, dataclass

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.dates import Date, Frequency, Term
from quant_toolkit.finance.instruments.enums import AmortizationType
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category


@serializable("Amortization")
@dataclass(frozen=True)
class Amortization(CommonObject):
    """Contractual rule for generating the outstanding balance.

    Parameters
    ----------
    method : AmortizationType
        Bullet, StraightLine or LevelPay. For explicit balances supply a
        ``NotionalSchedule`` directly to the principal.
    start, end : Date, optional
        Amortization window, defaulting to effective date and maturity.
    term : Term, optional
        Solve horizon from the start. A longer horizon leaves a balloon.
    frequency : Frequency, optional
        Principal frequency. Defaults to the payment frequency.
    """

    method: AmortizationType = AmortizationType.Bullet
    _: KW_ONLY
    start: Date | None = None
    end: Date | None = None
    term: Term | None = None
    frequency: Frequency | None = None

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.method, AmortizationType) or self.method is AmortizationType.Custom:
            result.add_failure(
                "use Bullet, StraightLine, LevelPay or supply a NotionalSchedule",
                path="method",
                category=Category.InvalidPrincipal,
            )
        if self.method is AmortizationType.Bullet and any(
            value is not None for value in (self.start, self.end, self.term, self.frequency)
        ):
            result.add_failure(
                "a bullet has no amortization window, term or principal frequency",
                path="method",
                category=Category.InvalidPrincipal,
            )
        if self.frequency is not None and not isinstance(self.frequency, Frequency):
            result.add_failure("expected a principal frequency", path="frequency", category=Category.InvalidPrincipal)
        if self.term is not None and (not isinstance(self.term, Term) or self.term.shape or self.term.term_length <= 0):
            result.add_failure("amortization term must be positive", path="term", category=Category.InvalidPrincipal)
        if self.start is not None and not isinstance(self.start, Date):
            result.add_failure("amortization start must be a Date", path="start", category=Category.InvalidPrincipal)
        if self.end is not None and not isinstance(self.end, Date):
            result.add_failure("amortization end must be a Date", path="end", category=Category.InvalidPrincipal)
        if isinstance(self.start, Date) and isinstance(self.end, Date) and self.start >= self.end:
            result.add_failure("amortization start must precede end", path="end", category=Category.InvalidPrincipal)
