"""Numeric leg specifications passed from contract lowering to the portfolio compiler."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from quant_toolkit.finance.instruments.leg import CouponRow, RateKind
from quant_toolkit.finance.instruments.schedules import ObservationSchedule, PaymentSchedule, observation_offsets
from quant_toolkit.finance.pricing.kernels.inputs import NO_CAP, NO_FLOOR

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
DateArray = NDArray[np.datetime64]


# Rates and bounds are float64. Only the two enum codes need integer storage.
_COLUMNS = {name: np.int8 if name in ("rate_kind", "margin") else np.float64 for name in CouponRow._fields}
_UNBOUNDED = {"index_floor": NO_FLOOR, "cap": NO_CAP, "floor": NO_FLOOR}
_PRINCIPAL = CouponRow(RateKind.Fixed, fixed_rate=1.0)._asdict() | _UNBOUNDED


@dataclass(frozen=True)
class CouponTerms:
    """Resolved coupon columns for one leg, one value per accrual period.

    Attributes
    ----------
    rate_kind : ndarray of int8, shape (n_periods,)
        ``RateKind`` code of the governing coupon.
    fixed_rate : ndarray of float64, shape (n_periods,)
        Annual decimal rate on fixed periods, 0 elsewhere.
    spread : ndarray of float64, shape (n_periods,)
        Annual decimal spread over the index, 0 on fixed periods.
    index_floor, floor : ndarray of float64, shape (n_periods,)
        Lower bounds on the index and the coupon. ``NO_FLOOR`` means none.
    cap : ndarray of float64, shape (n_periods,)
        Upper bound on the coupon. ``NO_CAP`` means none.
    margin : ndarray of int8, shape (n_periods,)
        ``MarginTreatment`` code.
    """

    rate_kind: NDArray[np.int8]
    fixed_rate: FloatArray
    spread: FloatArray
    index_floor: FloatArray
    cap: FloatArray
    floor: FloatArray
    margin: NDArray[np.int8]

    @classmethod
    def from_events(cls, rows: Sequence[CouponRow], governing: IntArray) -> CouponTerms:
        """Encode absent bounds once per event, then select the governing event for each period.

        Parameters
        ----------
        rows : sequence of CouponRow, length n_events
            Lowered values of each coupon event.
        governing : ndarray of intp, shape (n_periods,)
            Event index governing each accrual period.
        """
        columns = zip(*rows, strict=True)
        arrays = {}
        for (name, dtype), values in zip(_COLUMNS.items(), columns, strict=True):
            if name in _UNBOUNDED:
                values = [_UNBOUNDED[name] if value is None else value for value in values]
            arrays[name] = np.asarray(values, dtype=dtype)[governing]
        return cls(**arrays)

    @classmethod
    def for_flows(cls, size: int) -> CouponTerms:
        """Allocate uninitialized columns for all portfolio flows."""
        return cls(**{name: np.empty(size, dtype=dtype) for name, dtype in _COLUMNS.items()})

    def write_leg(self, coupon: CouponTerms, periods: slice, principal: slice) -> None:
        """Copy period columns without broadcasting and fill principal rows at unit rate."""
        shape = (periods.stop - periods.start,)
        source, destination = vars(coupon), vars(self)
        for name in _COLUMNS:
            column = source[name]
            if column.shape != shape:
                raise ValueError(
                    f"leg coupon {name} must have one value per period: expected {shape}, got {column.shape}"
                )
            destination[name][periods] = column
            if principal.start != principal.stop:
                destination[name][principal] = _PRINCIPAL[name]


@dataclass
class LegSpec:
    """Compiler input for one signed leg, fully resolved to numbers and curve names.

    payment_schedule : PaymentSchedule
        Accrual and settlement dates, fractions and stub flags.
    observation_schedule : ObservationSchedule or None
        Fixing and interest windows, absent on fixed legs.
    observation_offsets : ndarray of intp or None
        Eager mapping from accrual periods to observation rows.
    coupon : CouponTerms
        Governing coupon terms per accrual period.
    sign : float
        +1 receive / -1 pay.
    discount_curve, projection_curve : str
        Curve names resolved against the MarketContext at reprice time.  ``projection_curve``
        is ``None`` on a wholly fixed leg.
    notional : ndarray of float64, shape (n_periods,)
        Notional outstanding over each accrual period.  A bullet repeats one amount; scheduled
        amortisation (straight-line, dated balances, fixed level-pay) is any vector known at
        compile time.  A notional that depends on the realised rate (level-pay on a floater,
        rate-driven prepayment) is not a column and is not supported here.
    instrument : int
        Instrument index, so leg PVs roll up to net instrument PV.
    principal_dates : ndarray of datetime64[D], shape (n_principal,)
    principal_amounts : ndarray of float64, shape (n_principal,)
        Unsigned principal cash on top of the coupons, from ``principal_flows``.  Lowered as
        fixed flows with ``rate = period_frac = 1``, so ``cash = amount`` and no kernel knows
        about them.
    """

    payment_schedule: PaymentSchedule
    coupon: CouponTerms
    sign: float
    discount_curve: str
    projection_curve: str | None
    notional: FloatArray
    instrument: int = 0
    principal_dates: DateArray = field(default_factory=lambda: np.empty(0, dtype="datetime64[D]"))
    principal_amounts: FloatArray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    observation_schedule: ObservationSchedule | None = None
    observation_offsets: IntArray | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        """Map by interest dates so lookback and repeated lockout fixings leave offsets unchanged."""
        obs = self.observation_schedule
        if obs is not None:
            starts = self.payment_schedule.accrual_starts
            self.observation_offsets = observation_offsets(starts, obs.interest_starts)

    @property
    def n_flows(self) -> int:
        """Number of coupons and principal payments on the leg."""
        return self.payment_schedule.n_periods + self.principal_amounts.size

    @property
    def schedule(self) -> PaymentSchedule:
        """Payment schedule for existing consumers of the leg's accrual grid."""
        return self.payment_schedule
