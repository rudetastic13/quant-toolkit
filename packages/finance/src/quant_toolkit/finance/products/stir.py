"""SOFR futures by dealer ticker or exchange code."""

from __future__ import annotations

import re
from dataclasses import KW_ONLY, InitVar, dataclass, field
from typing import Callable

import numpy as np

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments.enums import RateKind
from quant_toolkit.finance.instruments.leg import (
    PaymentConvention,
    FloatingCoupon,
    Leg,
    ObservationConvention,
    Principal,
)
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.leg._validation import finite_amount
from quant_toolkit.finance.instruments.resolver import STDCSA, funding_curve_name

MONTH_CODES = "FGHJKMNQUVXZ"
QUARTERLY = frozenset({3, 6, 9, 12})
_TICKER = re.compile(r"^([A-Z0-9]+?)([FGHJKMNQUVXZ])(\d{1,2})$")


def imm_date(year: int, month: int) -> Date:
    """Third Wednesday of a quarterly contract month."""
    if month not in QUARTERLY:
        raise ValueError("IMM month must be March, June, September, or December")
    first = np.datetime64(f"{year:04d}-{month:02d}-01", "D")
    # numpy weekday: 1970-01-01 was Thursday; Monday=0 after the +3 shift.
    weekday = int((first.astype(np.int64) + 3) % 7)
    first_wednesday = first + np.timedelta64((2 - weekday) % 7, "D")
    return Date.from_numpy(first_wednesday + np.timedelta64(14, "D"))


def next_quarterly_imm(date: Date) -> Date:
    """Quarterly IMM immediately following ``date``."""
    year = date.year
    candidates = [(year, m) for m in (3, 6, 9, 12)] + [(year + 1, 3)]
    for y, m in candidates:
        candidate = imm_date(y, m)
        if candidate > date:
            return candidate
    raise AssertionError("unreachable")


def _contract_month(month: str | tuple[int, int]) -> tuple[int, int]:
    if isinstance(month, tuple):
        year, number = int(month[0]), int(month[1])
    else:
        label = month.strip().upper()
        if "-" in label:
            year_text, month_text = label.split("-", 1)
            year, number = int(year_text), int(month_text)
        else:
            if len(label) < 2 or label[0] not in MONTH_CODES:
                raise ValueError("contract month must look like 'Z26', '2026-12', or (2026, 12)")
            number = MONTH_CODES.index(label[0]) + 1
            yy = int(label[1:])
            year = 2000 + yy if yy < 100 else yy
    if not 1 <= number <= 12:
        raise ValueError(f"invalid contract month {number}")
    return year, number


def _first_business_day(year: int, month: int) -> Date:
    first = np.datetime64(f"{year:04d}-{month:02d}-01", "D")
    return Date.from_numpy(np.busday_offset(first, 0, roll="forward"))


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
    """Exchange terms, including currency per basis point in point_value."""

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
    """Resolve root, month code and year. One-digit years select the earliest live window."""
    if not isinstance(ticker, str):
        raise ValueError("ticker must be a string")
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


@serializable("SofrFuture")
@dataclass(frozen=True)
class SofrFuture(CommonObject, Priceable):
    """A signed position in a monthly or quarterly SOFR future.

    Accepts dealer tickers (SFRU26) and exchange codes (SR3U26). Pass as_of
    to require a live contract or resolve a single-digit year. Convexity is
    an additive decimal rate. P&L requires an entry price in price points.
    """

    ticker: str
    _: KW_ONLY
    contracts: float = 1.0
    entry_price: float | None = None
    convexity: float = 0.0
    funding_id: str = STDCSA
    as_of: InitVar[Date | None] = None
    contract: FuturesContract = field(init=False, compare=False, repr=False)
    leg: Leg = field(init=False, compare=False, repr=False)

    def __post_init__(self, as_of: Date | None) -> None:
        contract, year, month = parse_ticker(self.ticker, as_of)
        start, end = contract.window(year, month)
        if as_of is not None and end <= as_of:
            raise ValueError(f"{self.ticker} reference period ended by {as_of}")
        if not 2000 <= year <= 2099:
            raise ValueError("two-digit tickers require a contract year in 2000–2099")
        object.__setattr__(self, "ticker", f"{contract.root}{MONTH_CODES[month - 1]}{year % 100:02d}")
        object.__setattr__(self, "contract", contract)
        leg = Leg(
            effective=start,
            maturity=end,
            currency=contract.rate_index.currency,
            principal=Principal(1.0),
            payment=PaymentConvention(
                payment_frequency=Frequency.Once,
                day_count_method=contract.day_count_method,
                bdc_accrual=BDC.NoAdjustment,
                payment_calendar="no_holidays",
            ),
            coupon=FloatingCoupon(contract.rate_index, rate_kind=contract.rate_kind),
            observation=ObservationConvention(reset_frequency=Frequency.Daily, calendar="no_holidays"),
        )
        object.__setattr__(self, "leg", leg)
        self.validate()

    def _validation_components(self) -> dict[str, Leg]:
        return {"leg": self.leg}

    def _validate_impl(self, result: ValidationResult) -> None:
        for name in ("contracts", "convexity", "entry_price"):
            value = getattr(self, name)
            if name == "entry_price" and value is None:
                continue
            if not finite_amount(value):
                result.add_failure("expected a finite number", path=name)
        try:
            funding_curve_name(self.currency, self.funding_id)
        except (TypeError, ValueError) as exc:
            result.add_failure(str(exc), path="funding_id")

    @classmethod
    def from_contract_month(
        cls,
        *,
        contract: str,
        month: str | tuple[int, int],
        as_of: Date,
        contracts: float = 1.0,
        entry_price: float | None = None,
        convexity: float = 0.0,
        funding_id: str = STDCSA,
    ) -> SofrFuture:
        """Resolve an exchange contract month such as SR3 and 2026-09."""
        year, number = _contract_month(month)
        if not 2000 <= year <= 2099:
            raise ValueError("two-digit tickers require a contract year in 2000–2099")
        return cls(
            f"{contract}{MONTH_CODES[number - 1]}{year % 100:02d}",
            as_of=as_of,
            contracts=contracts,
            entry_price=entry_price,
            convexity=convexity,
            funding_id=funding_id,
        )

    @property
    def ref_start(self) -> Date:
        return self.leg.effective

    @property
    def ref_end(self) -> Date:
        return self.leg.maturity

    @property
    def currency(self) -> str:
        return self.leg.currency

    @property
    def rate_index(self) -> CurveKey:
        return self.contract.rate_index

    @property
    def point_value(self) -> float:
        return self.contract.point_value

    @property
    def legs(self) -> tuple[tuple[Leg, float], ...]:
        """One reference period at unit notional."""
        return ((self.leg, 1.0),)
