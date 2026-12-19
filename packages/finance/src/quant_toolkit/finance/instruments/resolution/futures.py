"""SOFR futures contracts and contract-month date resolution."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_toolkit.common.object.serializer import serializable
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Frequency
from quant_toolkit.finance.instruments.enums import CouponType
from quant_toolkit.finance.instruments.leg import FloatingCoupon, Leg, ObservationConvention, Principal
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.resolution.resolver import curve_name

_MONTH_CODES = {code: month for month, code in enumerate("FGHJKMNQUVXZ", start=1)}
_QUARTERLY = frozenset({3, 6, 9, 12})


def imm_date(year: int, month: int) -> Date:
    """Third Wednesday of a quarterly contract month."""
    if month not in _QUARTERLY:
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
            if len(label) < 2 or label[0] not in _MONTH_CODES:
                raise ValueError("contract month must look like 'Z26', '2026-12', or (2026, 12)")
            number = _MONTH_CODES[label[0]]
            yy = int(label[1:])
            year = 2000 + yy if yy < 100 else yy
    if not 1 <= number <= 12:
        raise ValueError(f"invalid contract month {number}")
    return year, number


def _first_business_day(year: int, month: int) -> Date:
    first = np.datetime64(f"{year:04d}-{month:02d}-01", "D")
    return Date.from_numpy(np.busday_offset(first, 0, roll="forward"))


def _reference_period(contract: str, year: int, month: int) -> tuple[Date, Date, CouponType, float]:
    """Reference window, coupon style and default point value of one contract month.

    Raises
    ------
    ValueError
        For an unsupported contract code, or an SR3 month outside March, June, September
        and December.
    """
    if contract == "SR3":
        if month not in _QUARTERLY:
            raise ValueError("SR3 trades quarterly IMM months H/M/U/Z")
        start = imm_date(year, month)
        return start, next_quarterly_imm(start), CouponType.GeometricAveraged, 25.0
    if contract == "SR1":
        next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
        # The final fixing accrues through the first business day of the next month.
        end = _first_business_day(next_year, next_month)
        return _first_business_day(year, month), end, CouponType.ArithmeticAveraged, 41.666666666666664
    raise ValueError("supported SOFR futures are 'SR1' and 'SR3'")


@serializable("legacy.SofrFuture")  # retired once products.stir replaces it
@dataclass(frozen=True, kw_only=True)
class SofrFuture(Priceable):
    """Resolved SR1/SR3 future, independent of curves and market state.

    The contract code and month are the authored terms. The reference window and the
    averaging or compounding rule follow from them. ``future(market, requests)`` prices
    standalone through ``FuturesPricer``.

    Parameters
    ----------
    contract : str
        ``"SR1"`` or ``"SR3"``.
    month : str
        Contract month as ``"YYYY-MM"``.
    """

    contract: str
    month: str
    day_count_method: DayCountMethod = DayCountMethod.Actual360
    currency: str = "USD"
    index_name: str = "USD.SOFR.1D"
    funding_id: str = "STDCSA"
    point_value: float = 25.0
    contracts: float = 1.0
    entry_price: float | None = None
    convexity: float = 0.0

    def __post_init__(self) -> None:
        self._period()  # an unsupported code or month fails on construction

    def _period(self) -> tuple[Date, Date, CouponType, float]:
        return _reference_period(self.contract, *_contract_month(self.month))

    @property
    def ref_start(self) -> Date:
        """First day of the reference period."""
        return self._period()[0]

    @property
    def ref_end(self) -> Date:
        """End of the reference period: the last fixing accrues up to this date."""
        return self._period()[1]

    @property
    def coupon_type(self) -> CouponType:
        """Compounded for SR3, arithmetic average for SR1."""
        return self._period()[2]

    @property
    def legs(self) -> tuple[tuple[Leg, float], ...]:
        """The reference period as one validated unit-notional leg: daily fixings compounded or averaged.

        Contract dates are already good business days, so no adjustment; fixings read every
        calendar day's rate (the exchange's weekday grid), hence ``no_holidays``.
        """
        start, end, coupon_type, _ = self._period()
        leg = Leg(
            effective=start,
            maturity=end,
            currency=self.currency,
            principal=Principal(1.0),
            payment_frequency=Frequency.Once,
            day_count_method=self.day_count_method,
            business_day_convention=BDC.NoAdjustment,
            pay_calendar="no_holidays",
            coupon=FloatingCoupon(
                CurveKey.parse(curve_name(self.currency, self.index_name)), rate_kind=coupon_type.rate_kind
            ),
            observation=ObservationConvention(reset_frequency=Frequency.Daily, calendar="no_holidays"),
        )
        leg.validate()
        return ((leg, 1.0),)

    @classmethod
    def from_contract_month(
        cls,
        *,
        contract: str,
        month: str | tuple[int, int],
        as_of: Date,
        currency: str = "USD",
        rate_index: str = "USD.SOFR.1D",
        funding_id: str = "STDCSA",
        point_value: float | None = None,
        contracts: float = 1.0,
        entry_price: float | None = None,
        convexity: float = 0.0,
    ) -> "SofrFuture":
        """Build a live future from its code and month (``"U26"``, ``"2026-09"`` or ``(2026, 9)``).

        Raises
        ------
        ValueError
            If the reference period has already ended as of ``as_of``.
        """
        code = contract.upper()
        year, number = _contract_month(month)
        _, end, _, default_point_value = _reference_period(code, year, number)
        if end <= as_of:
            raise ValueError("future reference period has already ended as of valuation date")
        return cls(
            contract=code,
            month=f"{year:04d}-{number:02d}",
            currency=currency,
            index_name=rate_index,
            funding_id=funding_id,
            point_value=default_point_value if point_value is None else float(point_value),
            contracts=float(contracts),
            entry_price=None if entry_price is None else float(entry_price),
            convexity=float(convexity),
        )
