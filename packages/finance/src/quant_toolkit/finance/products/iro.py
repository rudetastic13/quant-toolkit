"""Interest-rate options: European swaptions on a fixed-float underlying.

The option model is not a contract term: it follows the quoting units of the vol cube the
swaption resolves (``vol_name``, or the cube named after the underlying's index), so a Normal
cube prices Bachelier and a Lognormal cube prices Black.
"""

from __future__ import annotations

from dataclasses import dataclass

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, Term
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.resolution.resolver import STDCSA

from .vir import FixedFloatSwap


@serializable("Swaption")
@dataclass(frozen=True, kw_only=True)
class Swaption(CommonObject, Priceable):
    """European option to enter the underlying swap on the expiry date.

    Parameters
    ----------
    underlying : FixedFloatSwap
        Its fixed leg must pay a single rate (equal dated events qualify): that rate is the
        strike. Paying fixed makes a payer swaption, receiving fixed a receiver.
    expiry : Date
    position : float
        Number of options held: positive is bought, negative is sold.
    vol_name : str, optional
        The vol cube to resolve; ``None`` is the cube named after the underlying's index.
    """

    underlying: FixedFloatSwap
    expiry: Date
    position: float = 1.0
    vol_name: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def _validation_components(self) -> dict[str, object]:
        return {"underlying": self.underlying}

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.underlying, FixedFloatSwap):
            result.add_failure(
                "the underlying must be a FixedFloatSwap", path="underlying", category=Category.InvalidPairing
            )
        elif not self.underlying.fixed_leg.is_constant_coupon:
            result.add_failure(
                "a vanilla swaption needs a single fixed rate as its strike",
                path="underlying.fixed_leg.coupon",
                category=Category.InvalidPairing,
            )
        if not isinstance(self.expiry, Date):
            result.add_failure("expiry must be a Date", path="expiry")

    @property
    def payer(self) -> bool:
        """True for the right to pay fixed."""
        return self.underlying.payer

    @property
    def strike(self) -> float:
        return self.underlying.fixed_rate

    @classmethod
    def european(
        cls,
        *,
        notional: float,
        strike: float,
        expiry: str,
        swap_tenor: str,
        as_of: Date,
        payer: bool = True,
        position: float = 1.0,
        rate_index: str | CurveKey = "USD.SOFR.1D",
        funding_id: str = STDCSA,
        vol_name: str | None = None,
        fixing_calendar: str | None = None,
    ) -> Swaption:
        """Option on a spot-starting swap at expiry, from trader terms.

        Parameters
        ----------
        notional : float
            Unsigned underlying notional.
        strike : float
            Fixed rate of the underlying, annual decimal.
        expiry, swap_tenor : str
            Option expiry from ``as_of`` and underlying tenor from expiry, e.g. ``"1Y"``, ``"5Y"``.
        payer : bool
            True for the right to pay fixed.
        rate_index : str or CurveKey
            Full projection key of the underlying's floating leg.
        """
        expiry_date = as_of + Term.from_str(expiry)
        build = FixedFloatSwap.pay if payer else FixedFloatSwap.receive
        underlying = build(
            fixed_rate=float(strike),
            notional=abs(float(notional)),
            rate_index=rate_index,
            tenor=swap_tenor,
            as_of=expiry_date,
            funding_id=funding_id,
            fixing_calendar=fixing_calendar,
        )
        return cls(underlying=underlying, expiry=expiry_date, position=float(position), vol_name=vol_name)
