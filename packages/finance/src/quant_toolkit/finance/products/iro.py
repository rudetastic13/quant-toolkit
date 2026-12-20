"""European swaptions on fixed-float swaps."""

from dataclasses import dataclass

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date, Term
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category
from quant_toolkit.finance.instruments.enums import PrincipalExchange
from quant_toolkit.finance.instruments.leg._validation import finite_amount
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.resolver import STDCSA

from .vir import FixedFloatSwap


@serializable("Swaption")
@dataclass(frozen=True, init=False)
class Swaption(CommonObject, Priceable):
    """European right to enter a swap. Positive position buys the option.

    Supply an unsigned notional, decimal strike and swap tenor for a swap
    starting spot from expiry. Alternatively supply the underlying directly.
    Its fixed leg determines both the strike and payer direction.
    """

    underlying: FixedFloatSwap
    expiry: Date
    position: float
    vol_name: str | None

    def __init__(
        self,
        *,
        expiry: Date | str,
        notional: float | None = None,
        strike: float | None = None,
        swap_tenor: str | None = None,
        as_of: Date | None = None,
        payer: bool | None = None,
        position: float = 1.0,
        rate_index: str | CurveKey | None = None,
        currency: str | None = None,
        index_tenor: str | Term | None = None,
        funding_id: str | None = None,
        vol_name: str | None = None,
        fixing_calendar: str | None = None,
        underlying: FixedFloatSwap | None = None,
    ) -> None:
        if isinstance(expiry, str):
            if as_of is None:
                raise TypeError("a relative expiry requires as_of")
            expiry = as_of + Term.from_str(expiry)
        if underlying is None:
            if notional is None or strike is None or swap_tenor is None:
                raise TypeError("supply notional, strike and swap_tenor or an underlying swap")
            if not finite_amount(notional) or notional <= 0:
                raise ValueError("swaption notional must be positive")
            if payer is not None and not isinstance(payer, bool):
                raise TypeError("payer must be a bool")
            underlying = FixedFloatSwap(
                notional=notional if payer is False else -notional,
                fixed_rate=strike,
                tenor=swap_tenor,
                as_of=expiry,
                rate_index=rate_index,
                currency=currency,
                index_tenor=index_tenor,
                fixing_calendar=fixing_calendar,
                funding_id=STDCSA if funding_id is None else funding_id,
            )
        else:
            quoted = (notional, strike, swap_tenor, payer, rate_index, currency, index_tenor)
            overrides = (funding_id, fixing_calendar)
            if any(term is not None for term in (*quoted, *overrides)):
                raise TypeError("supply either an underlying swap or its terms")
        object.__setattr__(self, "underlying", underlying)
        object.__setattr__(self, "expiry", expiry)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "vol_name", vol_name)
        self.validate()

    def _validation_components(self) -> dict[str, object]:
        return {"underlying": self.underlying}

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.expiry, Date):
            result.add_failure("expiry must be a Date", path="expiry")
        if not finite_amount(self.position):
            result.add_failure("position must be finite", path="position")
        swap = self.underlying
        if not isinstance(swap, FixedFloatSwap):
            result.add_failure("expected a FixedFloatSwap", path="underlying", category=Category.InvalidPairing)
            return
        if swap.fixed_leg.notional == 0:
            result.add_failure("the fixed leg needs a nonzero annuity", path="underlying.fixed_leg.principal.notional")
        if not swap.fixed_leg.is_constant_coupon:
            result.add_failure(
                "a vanilla swaption requires a single strike",
                path="underlying.fixed_leg.coupon",
                category=Category.InvalidPairing,
            )
        # The unit-coupon pricer uses the entire fixed leg PV as the annuity.
        for side in ("fixed_leg", "floating_leg"):
            leg = getattr(swap, side)
            if leg.principal.exchange is not PrincipalExchange.Unused:
                result.add_failure("principal exchanges are unsupported", path=f"underlying.{side}.principal.exchange")
            if isinstance(self.expiry, Date) and self.expiry > leg.effective:
                result.add_failure("expiry must precede or equal the swap start", path=f"underlying.{side}.effective")

    @property
    def payer(self) -> bool:
        """Whether exercise pays fixed."""
        return self.underlying.payer

    @property
    def strike(self) -> float:
        """Annual fixed rate as a decimal."""
        return self.underlying.fixed_rate
