"""Leg measures over a compiled batch. Coupon analytics hold contractual balances fixed."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from quant_toolkit.finance.pricing.kernels.inputs import FloatArray, KernelInputs, KernelResult
from quant_toolkit.finance.pricing.types import RateKind


class CouponGeometry(NamedTuple):
    """Fixed coupon rows, owning instruments and signed accrual weights."""

    rows: NDArray[np.intp]
    instrument: NDArray[np.intp]
    weights: FloatArray
    n_instruments: int


class FixedCoupons(NamedTuple):
    """Signed coupon sensitivity per unit rate and contractual coupon PV by instrument."""

    signed_annuity: FloatArray
    coupon_pv: FloatArray


def coupon_geometry(inputs: KernelInputs, flow_legs: NDArray[np.intp]) -> CouponGeometry:
    """Prepare the fixed coupon rows once. Principal also uses the fixed-rate kernel."""
    rows = np.flatnonzero((inputs.rate_kind == RateKind.Fixed) & ~inputs.is_principal)
    instrument = inputs.leg_instrument[flow_legs[rows]]
    weights = inputs.sign[rows] * inputs.notional[rows] * inputs.period_frac[rows]
    for column in (rows, instrument, weights):
        column.flags.writeable = False
    return CouponGeometry(rows, instrument, weights, inputs.n_instruments)


def fixed_coupons(geometry: CouponGeometry, kernel: KernelResult) -> FixedCoupons:
    """Aggregate discounted signed accruals and coupon PVs over the same rows."""
    if kernel.df is None:
        raise NotImplementedError("pv01 / annuity / par_coupon need payment discount factors from the engine")
    rows, instrument, weights, n = geometry
    return FixedCoupons(
        np.bincount(instrument, weights * kernel.df[rows], minlength=n),
        np.bincount(instrument, kernel.flow_pv[rows], minlength=n),
    )


def pv(kernel: KernelResult) -> FloatArray:
    """Signed PV per instrument, including principal exchanges."""
    return kernel.instrument_pv


def leg_pvs(kernel: KernelResult) -> FloatArray:
    """Signed PV per leg in compiled order."""
    return kernel.leg_pv


def annuity(fixed_coupons: FixedCoupons) -> FloatArray:
    """Unsigned PV of one unit of fixed coupon per instrument."""
    return np.abs(fixed_coupons.signed_annuity)


def pv01(fixed_coupons: FixedCoupons) -> FloatArray:
    """Signed PV change for a one basis point increase in fixed coupons."""
    return fixed_coupons.signed_annuity * 1e-4


def par_coupon(pv: FloatArray, fixed_coupons: FixedCoupons) -> FloatArray:
    """Flat decimal coupon giving zero PV, or NaN where there is no coupon exposure."""
    signed = fixed_coupons.signed_annuity
    return np.divide(fixed_coupons.coupon_pv - pv, signed, out=np.full(signed.shape, np.nan), where=signed != 0)


def par_spread(inputs: KernelInputs, spread_legs: tuple[int, ...], kernel: KernelResult) -> FloatArray:
    """Solve PV + (par - spread) * signed annuity = 0 for each quoted basis leg.

    Exclude principal payments. Positions without a quoted leg or remaining
    spread exposure return NaN.
    """
    out = np.full(inputs.n_instruments, np.nan)
    if not spread_legs:
        return out
    if kernel.df is None:
        raise NotImplementedError("par_spread needs payment discount factors from the engine")
    quoted = np.asarray(spread_legs)
    rows = inputs.leg_instrument[quoted]
    weights = inputs.sign * inputs.notional * inputs.period_frac * kernel.df
    weights[inputs.is_principal] = 0.0
    annuity = np.add.reduceat(weights, inputs.leg_offsets)[quoted]
    live = annuity != 0.0
    spread = inputs.spread[inputs.leg_offsets[quoted]]
    out[rows[live]] = spread[live] - kernel.instrument_pv[rows[live]] / annuity[live]
    return out
