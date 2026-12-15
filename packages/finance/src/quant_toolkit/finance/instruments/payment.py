"""Known cash payments independent of a leg's interest and principal."""

from dataclasses import dataclass
from math import isfinite

from quant_toolkit.common.object import Validatable, ValidationResult
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.instruments.resolution.resolver import STDCSA, funding_curve_name


@dataclass(frozen=True, kw_only=True)
class Payment(Validatable):
    """One unconditional cash amount, such as an unwind fee or option premium.

    Parameters
    ----------
    payment_date : Date
        Contractual settlement date after any business-day adjustment.
    currency : str
        Currency of the amount and its present value.
    amount : float
        Signed cash in currency units. Positive means receive, negative means pay.
        Apply trade direction once when specifying this amount.
    funding_id : str, optional
        Discounting convention for this payment. Defaults to the standard CSA.
        Pass the trade's funding identifier to use the same discount curve.

    Notes
    -----
    A payment has no accrual period, projection index or balance. An exercise
    fee becomes a known payment only once the exercise condition is satisfied.
    """

    payment_date: Date
    currency: str
    amount: float
    funding_id: str = STDCSA

    def __post_init__(self) -> None:
        self.validate()

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if not isinstance(self.payment_date, Date):
            result.add_failure("payment_date must be a Date")
        if self.amount is None or not isfinite(self.amount):
            result.add_failure("payment amount must be finite")
        if not isinstance(self.currency, str) or not isinstance(self.funding_id, str):
            result.add_failure("currency and funding_id must be strings")
        else:
            try:
                funding_curve_name(self.currency, self.funding_id)
            except ValueError as error:
                result.add_failure(str(error))
        return result

    @property
    def discount_curve(self) -> str:
        """Market key for discounting, e.g. ``USD.STDCSA``."""
        return funding_curve_name(self.currency, self.funding_id)
