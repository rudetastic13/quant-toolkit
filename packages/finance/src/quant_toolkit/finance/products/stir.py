"""Short-term interest-rate products: SOFR futures identified by their ticker.

A futures contract is the ticker the desk trades with dealers: ``SFRU26`` is the three-month
SOFR future for September 2026, ``SERH26`` the one-month future for March 2026. The root names a
row of :data:`CONTRACTS`, which fixes everything the exchange defines: currency, index, how the
daily fixings combine, the reference window and the point value. The product stores the ticker
and the position terms; everything else is read from the contract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments.enums import RateKind
from quant_toolkit.finance.instruments.leg import FloatingCoupon, Leg, ObservationConvention, Principal
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.resolution.futures import _first_business_day, imm_date, next_quarterly_imm
from quant_toolkit.finance.instruments.resolution.resolver import STDCSA

MONTH_CODES = "FGHJKMNQUVXZ"
QUARTERLY = frozenset({3, 6, 9, 12})
_TICKER = re.compile(r"^([A-Z0-9]+?)([FGHJKMNQUVXZ])(\d{1,2})$")


def _imm_quarter(year: int, month: int) -> tuple[Date, Date]:
    """Third Wednesday of the contract month to the next quarterly IMM date."""
    start = imm_date(year, month)
    return start, next_quarterly_imm(start)


def _calendar_month(year: int, month: int) -> tuple[Date, Date]:
    """First business day of the month to the first business day of the next."""
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    return _first_business_day(year, month), _first_business_day(next_year, next_month)


@dataclass(frozen=True)
class FuturesContract:
    """Exchange terms shared by every month of one futures contract.

    Attributes
    ----------
    root : str
        Ticker root, e.g. ``"SFR"``.
    exchange_code : str
        The exchange's product code, accepted as an alternative root.
    rate_index : CurveKey
        Daily fixing index.
    rate_kind : RateKind
        ``Compounded`` or ``Averaged`` over the reference window.
    point_value : float
        Currency per contract per basis point of rate (0.01 of price).
    quarterly : bool
        Whether only March, June, September and December months trade.
    window : callable
        ``(year, month) -> (start, end)`` reference period for a contract month.
    """

    root: str
    exchange_code: str
    rate_index: CurveKey
    rate_kind: RateKind
    point_value: float
    quarterly: bool
    window: Callable[[int, int], tuple[Date, Date]]
    day_count_method: DayCountMethod = DayCountMethod.Actual360


CONTRACTS: dict[str, FuturesContract] = {
    contract.root: contract
    for contract in (
        FuturesContract(
            root="SFR",
            exchange_code="SR3",
            rate_index=CurveKey.parse("USD.SOFR.1D"),
            rate_kind=RateKind.Compounded,
            point_value=25.0,  # $1mm notional over a quarter: 1e6 * 0.25 * 1e-4 per bp
            quarterly=True,
            window=_imm_quarter,
        ),
        FuturesContract(
            root="SER",
            exchange_code="SR1",
            rate_index=CurveKey.parse("USD.SOFR.1D"),
            rate_kind=RateKind.Averaged,
            point_value=41.666666666666664,  # $5mm notional over a month: 5e6 / 12 * 1e-4 per bp
            quarterly=False,
            window=_calendar_month,
        ),
    )
}
_BY_ROOT = {**CONTRACTS, **{contract.exchange_code: contract for contract in CONTRACTS.values()}}


def parse_ticker(ticker: str, as_of: Date | None = None) -> tuple[FuturesContract, int, int]:
    """Contract, year and month of a futures ticker.

    Parameters
    ----------
    ticker : str
        Root, month code and year: ``SFRU26``. The exchange code may replace the root
        (``SR3U26``). A single-digit year (``SFRU6``) needs ``as_of``.
    as_of : Date, optional
        Resolves a single-digit year to the earliest contract with that digit whose
        reference period has not ended on ``as_of``. The search starts one decade back, so a
        contract still fixing across a decade boundary resolves to itself.

    Returns
    -------
    contract : FuturesContract
    year, month : int

    Raises
    ------
    ValueError
        For an unknown root or month code, a non-quarterly month on a quarterly contract, or a
        single-digit year without ``as_of``.
    """
    match = _TICKER.match(ticker.strip().upper())
    if match is None:
        raise ValueError(f"{ticker!r} is not a futures ticker such as 'SFRU26'")
    root, code, digits = match.groups()
    contract = _BY_ROOT.get(root)
    if contract is None:
        raise ValueError(f"unknown futures root {root!r}; known roots are {sorted(_BY_ROOT)}")
    month = MONTH_CODES.index(code) + 1
    if contract.quarterly and month not in QUARTERLY:
        raise ValueError(f"{contract.root} trades quarterly months H, M, U and Z, not {code}")
    if len(digits) == 2:
        return contract, 2000 + int(digits), month
    if as_of is None:
        raise ValueError(f"{ticker!r} has a single-digit year; pass as_of to resolve its decade")
    decade = as_of.year // 10 * 10
    for year in (decade - 10 + int(digits), decade + int(digits), decade + 10 + int(digits)):
        if contract.window(year, month)[1] > as_of:
            return contract, year, month
    raise AssertionError("unreachable: the next decade's contract has not ended")


def _month_code(month: int) -> str:
    return MONTH_CODES[month - 1]


@serializable("SofrFuture")
@dataclass(frozen=True, kw_only=True)
class SofrFuture(CommonObject, Priceable):
    """A SOFR futures position identified by its ticker.

    Parameters
    ----------
    ticker : str
        Canonical ticker with a two-digit year, e.g. ``"SFRU26"``. Use :meth:`from_ticker`
        for exchange codes or single-digit years.
    contracts : float
        Signed number of contracts.
    entry_price : float, optional
        Trade price; P&L is reported only when it is known.
    convexity : float
        Futures-over-forward rate adjustment, in decimal rate.
    funding_id : str
        Discounting convention for the reference-period leg.
    """

    ticker: str
    contracts: float = 1.0
    entry_price: float | None = None
    convexity: float = 0.0
    funding_id: str = STDCSA

    def __post_init__(self) -> None:
        self.validate()

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.ticker, str):
            result.add_failure("ticker must be a string", path="ticker")
            return
        try:
            contract, year, month = parse_ticker(self.ticker)
        except ValueError as exc:
            result.add_failure(str(exc), path="ticker")
            return
        canonical = f"{contract.root}{_month_code(month)}{year % 100:02d}"
        if self.ticker != canonical:
            result.add_failure(f"store the canonical ticker {canonical!r}", path="ticker")

    @classmethod
    def from_ticker(
        cls,
        ticker: str,
        *,
        as_of: Date | None = None,
        contracts: float = 1.0,
        entry_price: float | None = None,
        convexity: float = 0.0,
        funding_id: str = STDCSA,
    ) -> SofrFuture:
        """Build a position from any accepted ticker spelling.

        Raises
        ------
        ValueError
            For an unparseable ticker, or one whose reference period ended on or before ``as_of``.
        """
        contract, year, month = parse_ticker(ticker, as_of)
        if as_of is not None and contract.window(year, month)[1] <= as_of:
            raise ValueError(f"{ticker} reference period ended before {as_of}")
        return cls(
            ticker=f"{contract.root}{_month_code(month)}{year % 100:02d}",
            contracts=float(contracts),
            entry_price=None if entry_price is None else float(entry_price),
            convexity=float(convexity),
            funding_id=funding_id,
        )

    # -- terms read from the contract -----------------------------------------------------

    def _terms(self) -> tuple[FuturesContract, int, int]:
        return parse_ticker(self.ticker)

    @property
    def contract(self) -> FuturesContract:
        return self._terms()[0]

    @property
    def ref_start(self) -> Date:
        contract, year, month = self._terms()
        return contract.window(year, month)[0]

    @property
    def ref_end(self) -> Date:
        """The last fixing accrues up to this date."""
        contract, year, month = self._terms()
        return contract.window(year, month)[1]

    @property
    def currency(self) -> str:
        return self.contract.rate_index.currency

    @property
    def index_name(self) -> str:
        return str(self.contract.rate_index)

    @property
    def point_value(self) -> float:
        return self.contract.point_value

    @property
    def legs(self) -> tuple[tuple[Leg, float], ...]:
        """The reference period as one validated unit-notional leg.

        Contract dates are good business days, so no adjustment; fixings read every
        calendar day's rate (the exchange's weekday grid), hence ``no_holidays``.
        """
        contract, year, month = self._terms()
        start, end = contract.window(year, month)
        leg = Leg(
            effective=start,
            maturity=end,
            currency=contract.rate_index.currency,
            principal=Principal(1.0),
            payment_frequency=Frequency.Once,
            day_count_method=contract.day_count_method,
            business_day_convention=BDC.NoAdjustment,
            pay_calendar="no_holidays",
            coupon=FloatingCoupon(contract.rate_index, rate_kind=contract.rate_kind),
            observation=ObservationConvention(reset_frequency=Frequency.Daily, calendar="no_holidays"),
        )
        leg.validate()
        return ((leg, 1.0),)
