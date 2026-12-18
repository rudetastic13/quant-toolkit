"""Opening balance, amortization and principal exchange instructions."""

from dataclasses import KW_ONLY, dataclass

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.instruments.enums import PrincipalExchange
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category

from ._validation import finite_amount
from .amortization import Amortization
from .schedules import NotionalSchedule


@serializable("Principal")
@dataclass(frozen=True)
class Principal(CommonObject):
    """Capital outstanding on a leg and the balance changes settled in cash.

    Parameters
    ----------
    notional : float
        Unsigned opening balance in the leg's currency. The product sets
        pay or receive direction.
    amortization : Amortization or NotionalSchedule, optional
        A generated balance rule or dated balances. A bullet is the default.
        The opening amount applies until the first explicit change.
    exchange : PrincipalExchange, optional
        Defaults to no exchanges. Initial exchanges the opening balance.
        Final settles each change and the remaining balance at maturity.
        Both includes the initial exchange and those subsequent cashflows.

    Notes
    -----
    Two legs can share a principal when they use the same contractual
    terms. Each leg checks the dates and frequencies against its own grid.
    """

    notional: float
    _: KW_ONLY
    amortization: Amortization | NotionalSchedule = Amortization()
    exchange: PrincipalExchange = PrincipalExchange.Unused

    def _validation_components(self) -> dict[str, object]:
        return {"amortization": self.amortization}

    def _validate_impl(self, result: ValidationResult) -> None:
        if not finite_amount(self.notional) or self.notional < 0:
            result.add_failure(
                "notional must be finite and nonnegative", path="notional", category=Category.InvalidPrincipal
            )
        if not isinstance(self.exchange, PrincipalExchange):
            result.add_failure("expected a PrincipalExchange", path="exchange", category=Category.InvalidPrincipal)
        if not isinstance(self.amortization, (Amortization, NotionalSchedule)):
            result.add_failure(
                "expected an Amortization or NotionalSchedule", path="amortization", category=Category.InvalidPrincipal
            )
