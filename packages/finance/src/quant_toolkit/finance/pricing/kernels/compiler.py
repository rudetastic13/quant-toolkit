"""Compiler: assemble a portfolio of lowered legs into columnar KernelInputs.

Contract lowering (``quant_toolkit.finance.pricing.pricers.legs``) resolves each leg's payment
grid, governing coupon per period, balances and principal flows into a :class:`LegSpec` of
numbers.  ``compile_portfolio`` only concatenates those per-leg columns, assigns curve ids
and builds the global observation grid (the compile-once step).  Repricing lives in the
engines (``quant_toolkit.finance.pricing.engines``), which all consume the same ``KernelInputs``.

Piecewise coupons (fixed -> float -> fixed step-ups, N switches) are native: a step-up is
a varying ``fixed_rate`` column and a switch a varying ``rate_kind`` column.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from quant_toolkit.finance.instruments.enums import MarginTreatment
from quant_toolkit.finance.instruments.schedules.payment_schedule import PaymentSchedule
from quant_toolkit.finance.pricing.kernels.inputs import (
    KernelInputs,
    NO_CAP,
    NO_FLOOR,
    NO_CURVE,
)
from quant_toolkit.finance.pricing.types import RateKind

FloatArray = np.ndarray
IntArray = np.ndarray
DateArray = np.ndarray

CouponRow = tuple[int, float, float, float, float, float, int]
"""One lowered coupon rule: rate kind, fixed rate, spread, index floor, cap, floor, margin."""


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

    rate_kind: IntArray
    fixed_rate: FloatArray
    spread: FloatArray
    index_floor: FloatArray
    cap: FloatArray
    floor: FloatArray
    margin: IntArray

    @classmethod
    def from_events(cls, rows: Sequence[CouponRow], governing: IntArray) -> CouponTerms:
        """Lower each distinct event once, then take the governing event for every period.

        Parameters
        ----------
        rows : sequence of CouponRow, length n_events
            Lowered values of each coupon event.
        governing : ndarray of intp, shape (n_periods,)
            Event index governing each accrual period.
        """
        kind, fixed, spread, index_floor, cap, floor, margin = zip(*rows)
        return cls(
            rate_kind=np.array(kind, dtype=np.int8)[governing],
            fixed_rate=np.array(fixed, dtype=np.float64)[governing],
            spread=np.array(spread, dtype=np.float64)[governing],
            index_floor=np.array(index_floor, dtype=np.float64)[governing],
            cap=np.array(cap, dtype=np.float64)[governing],
            floor=np.array(floor, dtype=np.float64)[governing],
            margin=np.array(margin, dtype=np.int8)[governing],
        )


@dataclass
class LegSpec:
    """Compiler input for one signed leg, fully resolved to numbers and curve names.

    schedule : PaymentSchedule
        Accrual, payment, reset and observation grids.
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

    schedule: PaymentSchedule
    coupon: CouponTerms
    sign: float
    discount_curve: str
    projection_curve: str | None
    notional: FloatArray
    instrument: int = 0
    principal_dates: DateArray = field(default_factory=lambda: np.empty(0, dtype="datetime64[D]"))
    principal_amounts: FloatArray = field(default_factory=lambda: np.empty(0, dtype=np.float64))


def compile_portfolio(legs: Sequence[LegSpec]) -> KernelInputs:
    """Assemble lowered legs into one columnar ``KernelInputs`` (compile once)."""
    curve_names: list[str] = []

    def curve_id(name: str | None) -> int:
        if name is None:
            return NO_CURVE
        if name not in curve_names:
            curve_names.append(name)
        return curve_names.index(name)

    # per-flow column accumulators
    pay, frac, sign, notl = [], [], [], []
    rkind, frate, spr, ifloor, cap, floor, marg = [], [], [], [], [], [], []
    disc, proj, rstart, rend = [], [], [], []
    principal_flag = []
    leg_offsets, leg_instrument = [], []

    # global obs accumulators
    obs_rs, obs_re, obs_w = [], [], []
    obs_offsets, obs_flow, obs_proj = [], [], []

    f = 0  # running flow count
    m = 0  # running obs count

    for leg in legs:
        ps = leg.schedule
        n = ps.n_periods
        leg_offsets.append(f)
        leg_instrument.append(leg.instrument)

        cpn = leg.coupon
        amounts = leg.notional
        for name, column in (("notional", amounts), ("coupon", cpn.rate_kind)):
            if column.shape != (n,):
                raise ValueError(
                    f"leg {name} must have one value per period: expected shape ({n},), got {column.shape}"
                )
        rk = cpn.rate_kind
        disc_id = curve_id(leg.discount_curve)
        proj_id = curve_id(leg.projection_curve)

        pay.append(ps.payment_dates)
        frac.append(ps.period_fracs)
        sign.append(np.full(n, float(leg.sign)))
        notl.append(amounts)
        rkind.append(rk)
        frate.append(cpn.fixed_rate)
        spr.append(cpn.spread)
        ifloor.append(cpn.index_floor)
        cap.append(cpn.cap)
        floor.append(cpn.floor)
        marg.append(cpn.margin)
        disc.append(np.full(n, disc_id, dtype=np.int64))
        proj.append(np.where(rk == RateKind.Fixed, NO_CURVE, proj_id).astype(np.int64))
        principal_flag.append(np.zeros(n, dtype=np.bool_))
        # Float projection windows: the schedule's governing reset windows (fixing type and
        # reset-frequency aware); accrual windows for schedules that didn't build them.
        has_reset = ps.reset_starts is not None
        rstart.append(ps.reset_starts if has_reset else ps.accrual_starts)
        rend.append(ps.reset_ends if has_reset else ps.accrual_ends)

        # Principal flows after the coupons: fixed rows with rate = period_frac = 1.
        k = leg.principal_amounts.shape[0]
        if k:
            dates = leg.principal_dates
            pay.append(dates)
            frac.append(np.ones(k))
            sign.append(np.full(k, float(leg.sign)))
            notl.append(leg.principal_amounts)
            rkind.append(np.full(k, RateKind.Fixed, dtype=np.int8))
            frate.append(np.ones(k))
            spr.append(np.zeros(k))
            ifloor.append(np.full(k, NO_FLOOR))
            cap.append(np.full(k, NO_CAP))
            floor.append(np.full(k, NO_FLOOR))
            marg.append(np.full(k, int(MarginTreatment.Inclusive), dtype=np.int8))
            disc.append(np.full(k, disc_id, dtype=np.int64))
            proj.append(np.full(k, NO_CURVE, dtype=np.int64))
            principal_flag.append(np.ones(k, dtype=np.bool_))
            rstart.append(dates)
            rend.append(dates)

        # global observation grid: only compounded/averaged periods contribute fixings
        needs_obs = (rk == RateKind.Compounded) | (rk == RateKind.Averaged)
        if needs_obs.any():
            if not ps.has_observation_grid:
                raise ValueError(
                    "leg has compounded/averaged periods but its PaymentSchedule has no "
                    "observation grid (build_payment_schedule(..., build_observations=True))."
                )
            leg_off = np.append(ps.obs_offsets, len(ps.obs_weights))
            for p in np.nonzero(needs_obs)[0]:
                s, e = int(leg_off[p]), int(leg_off[p + 1])
                obs_rs.append(ps.obs_fixing_starts[s:e])
                obs_re.append(ps.obs_fixing_ends[s:e])
                obs_w.append(ps.obs_weights[s:e])
                obs_offsets.append(m)
                obs_flow.append(f + int(p))
                obs_proj.append(proj_id)
                m += e - s

        f += n + k

    def cat(xs: list[np.ndarray], dtype) -> np.ndarray:
        """Concatenate per-leg columns, already typed at the source; empty when there are no legs."""
        return np.concatenate(xs) if xs else np.empty(0, dtype=dtype)

    day, f64 = "datetime64[D]", np.float64
    return KernelInputs(
        pay_dates=cat(pay, day),
        period_frac=cat(frac, f64),
        sign=cat(sign, f64),
        notional=cat(notl, f64),
        rate_kind=cat(rkind, np.int8),
        fixed_rate=cat(frate, f64),
        spread=cat(spr, f64),
        index_floor=cat(ifloor, f64),
        cap=cat(cap, f64),
        floor=cat(floor, f64),
        margin=cat(marg, np.int8),
        discount_curve=cat(disc, np.int64),
        proj_curve=cat(proj, np.int64),
        reset_starts=cat(rstart, day),
        reset_ends=cat(rend, day),
        is_principal=cat(principal_flag, np.bool_),
        leg_offsets=np.array(leg_offsets, dtype=np.intp),
        leg_instrument=np.array(leg_instrument, dtype=np.intp),
        n_instruments=(max(leg_instrument) + 1) if leg_instrument else 0,
        obs_starts=cat(obs_rs, day),
        obs_ends=cat(obs_re, day),
        obs_w=cat(obs_w, f64),
        obs_offsets=np.array(obs_offsets, dtype=np.intp),
        obs_flow=np.array(obs_flow, dtype=np.intp),
        obs_proj_curve=np.array(obs_proj, dtype=np.int64),
        curve_names=curve_names,
    )
