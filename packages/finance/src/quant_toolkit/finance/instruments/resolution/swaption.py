"""European swaption contracts."""
from __future__ import annotations

from dataclasses import dataclass

from quant_toolkit.common.object.serializer import serializable
from quant_toolkit.finance.dates import Date, Term
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.resolution.builders import Swap


@serializable("legacy.Swaption")  # retired once products.iro replaces it
@dataclass(frozen=True, kw_only=True)
class Swaption(Priceable):
    """European option on a forward-starting fixed/float swap.

    Contract terms only.  The option model is not a contract term: it follows the quoting
    convention of the vol cube the swaption resolves (``vol_name``, or the cube named after
    its rate index), so a Normal cube prices Bachelier and a Lognormal cube prices Black.
    ``swaption(market, requests)`` prices standalone through ``SwaptionPricer``.

    Parameters
    ----------
    underlying : Swap
        One fixed leg with a single rate against one wholly floating leg.  Its direction is the
        option's: paying fixed makes a payer, receiving fixed a receiver (see :attr:`payer`).
        The fixed rate is the strike; equal dated fixed events qualify.
    expiry : Date
    position : float
        Number of options held: positive is bought, negative is sold.  Scales PV, greeks and
        risk.
    vol_name : str or None
        The vol cube to resolve; ``None`` is the cube named after the rate index.

    Raises
    ------
    ValueError
        If the underlying is not one single-rate fixed leg against one wholly floating leg.
        A step-up has no single strike, and a fixed-to-floating leg is neither.
    """

    underlying: Swap
    expiry: Date
    position: float = 1.0
    vol_name: str | None = None

    def __post_init__(self):
        legs = list(self.underlying)
        fixed = [leg for leg in legs if leg.is_fixed and leg.is_constant_coupon]
        floating = [leg for leg in legs if leg.is_floating]
        if len(fixed) != 1 or len(floating) != 1:
            raise ValueError(
                "a swaption's underlying must be one single-rate fixed leg against one wholly floating leg"
            )

    @property
    def payer(self) -> bool:
        """True for the right to pay fixed: the underlying's pay leg is its fixed leg."""
        return self.underlying.pay_leg.is_fixed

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
        rate_index: str = "USD.SOFR.1D",
        currency: str = "USD",
        funding_id: str = "STDCSA",
        vol_name: str | None = None,
        fixing_calendar: str | None = None,
    ) -> "Swaption":
        expiry_date = as_of + Term.from_str(expiry)
        signed_notional = -abs(float(notional)) if payer else abs(float(notional))
        underlying = Swap.fixed_float_swap(
            notional=signed_notional,
            rate_index=rate_index,
            fixed_rate=float(strike),
            tenor=swap_tenor,
            as_of=expiry_date,
            currency=currency,
            funding_id=funding_id,
            fixing_calendar=fixing_calendar,
        )
        return cls(underlying=underlying, expiry=expiry_date, position=float(position), vol_name=vol_name)
