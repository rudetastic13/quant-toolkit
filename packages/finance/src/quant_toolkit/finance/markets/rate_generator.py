"""Convention-aware rate generation over registered yield curves."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import numpy as np

from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import DayCountMethod, period_fractions

if TYPE_CHECKING:
    from quant_toolkit.finance.products import FixedFloatSwap
    from quant_toolkit.finance.markets.context import MarketContext

FloatArray = np.ndarray
DateArray = np.ndarray


def _check_windows(starts: DateArray, ends: DateArray) -> tuple[DateArray, DateArray]:
    starts = np.asarray(starts).astype("datetime64[D]")
    ends = np.asarray(ends).astype("datetime64[D]")
    if starts.ndim != 1 or starts.shape != ends.shape:
        raise ValueError("starts and ends must be equally sized 1-D date arrays.")
    if np.isnat(starts).any() or np.isnat(ends).any():
        raise ValueError("rate windows cannot contain NaT.")
    if np.any(ends < starts):
        raise ValueError("rate window ends cannot precede starts.")
    return starts, ends


def _discount_pairs(curve, starts: DateArray, ends: DateArray) -> tuple[FloatArray, FloatArray]:
    """Evaluate shared date endpoints once and scatter them back into paired windows."""
    count = starts.size
    if count == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    all_dates = np.concatenate([starts, ends])
    # Daily overnight grids are dense over a bounded range. Factorizing their integer
    # ordinals with a bucket table avoids the O(M log M) sort in np.unique for large books.
    ordinals = all_dates.view(np.int64)
    lower = int(ordinals.min())
    span = int(ordinals.max()) - lower + 1
    if span <= 4 * ordinals.size:
        offsets = ordinals - lower
        seen = np.zeros(span, dtype=np.bool_)
        seen[offsets] = True
        unique_offsets = np.flatnonzero(seen)
        dates = (unique_offsets + lower).view("datetime64[D]")
        codes = np.empty(span, dtype=np.intp)
        codes[unique_offsets] = np.arange(unique_offsets.size)
        inverse = codes[offsets]
    else:
        dates, inverse = np.unique(all_dates, return_inverse=True)
    dfs = curve.discount_factor(dates)[inverse]
    return dfs[:count], dfs[count:]


@dataclass(frozen=True)
class RateGenerator:
    """Generate market rates from yield curves, conventions, and realized fixings.

    ``ZeroCurve`` supplies only discount state. This class owns the financial meaning of
    ratios of those discount factors: simple index rates, continuous interval forwards,
    compounded/averaged observation rates, and par swap rates.
    """

    market: MarketContext

    def simple_rate(
        self,
        curve_name: str,
        starts: DateArray,
        ends: DateArray,
        day_count: DayCountMethod | None = None,
    ) -> FloatArray:
        """Simple index rate over each window, overlaying realized fixings first."""
        starts, ends = _check_windows(starts, ends)
        yield_curve = self.market[curve_name]
        if day_count is None:
            if yield_curve.family is None:
                raise ValueError(
                    f"curve '{curve_name}' is a discount curve with no index; pass day_count for a simple rate"
                )
            day_count = yield_curve.family.day_count_method
        basis = day_count
        tau = period_fractions(basis, starts, ends)
        rates = np.zeros_like(tau, dtype=np.float64)

        fixing_path = yield_curve.historical_fixings
        realized = starts < yield_curve.origin
        if realized.any():
            if fixing_path is None:
                earliest = starts[realized].min()
                raise ValueError(
                    f"curve '{curve_name}' requires historical fixings for dates before "
                    f"{yield_curve.origin} (earliest requested: {earliest})."
                )
            rates[realized] = fixing_path.get_value(starts[realized])

        projected = ~realized & (tau > 0.0)
        if projected.any():
            df_start, df_end = _discount_pairs(yield_curve, starts[projected], ends[projected])
            rates[projected] = (df_start / df_end - 1.0) / tau[projected]
        return rates

    def spread(
        self,
        curve_name: str,
        over: str,
        starts: DateArray,
        ends: DateArray,
        day_count: DayCountMethod | None = None,
    ) -> FloatArray:
        """Simple-rate spread of ``curve_name`` over ``over`` per window, on one day count.

        Each curve's full rate is converted on ``day_count`` (:meth:`simple_rate`) and the two
        are subtracted, so this is the spread *in that convention*.  Converting the continuous
        spread alone would drop the ``r_over * tau`` cross term; the two curves' log-DFs add,
        so the continuous spread is exact but the convention spread is not its image.
        ``day_count`` defaults to ``curve_name``'s index basis; a discount key needs it passed.
        Realised windows (before the origin) need fixings on both curves, as ``simple_rate`` does.

        Raises
        ------
        ValueError
            If the keys are in different currencies (a cross-currency spread means nothing
            without FX), or ``curve_name`` is a discount key and ``day_count`` is omitted.
        """
        a, b = CurveKey.parse(curve_name), CurveKey.parse(over)
        if a.currency != b.currency:
            raise ValueError(f"spread of '{a}' over '{b}': the curves are in different currencies")
        if day_count is None:
            family = self.market[curve_name].family
            if family is None:
                raise ValueError(f"curve '{curve_name}' is a discount curve with no index; pass day_count for a spread")
            day_count = family.day_count_method
        return self.simple_rate(curve_name, starts, ends, day_count) - self.simple_rate(over, starts, ends, day_count)

    def continuous_forward_rate(
        self,
        curve_name: str,
        starts: DateArray,
        ends: DateArray,
    ) -> FloatArray:
        """Continuously-compounded interval forward on the curve's Act/365 clock."""
        starts, ends = _check_windows(starts, ends)
        days = (ends.astype(np.int64) - starts.astype(np.int64)).astype(np.float64)
        rates = np.zeros(days.size, dtype=np.float64)
        nonzero = days > 0.0
        if nonzero.any():
            curve = self.market[curve_name]
            log_start = curve.log_discount_factor(starts[nonzero])
            log_end = curve.log_discount_factor(ends[nonzero])
            rates[nonzero] = -(log_end - log_start) / (days[nonzero] / 365.0)
        return rates

    def compounded_rate(
        self,
        curve_name: str,
        starts: DateArray,
        ends: DateArray,
        weights: FloatArray,
        offsets: np.ndarray,
    ) -> FloatArray:
        """Geometrically compounded index rates reduced over an observation grid."""
        rates = self.simple_rate(curve_name, starts, ends)
        weights, offsets = self._check_observations(rates, weights, offsets)
        growth = np.expm1(np.add.reduceat(np.log1p(rates * weights), offsets))
        return growth / np.add.reduceat(weights, offsets)

    def averaged_rate(
        self,
        curve_name: str,
        starts: DateArray,
        ends: DateArray,
        weights: FloatArray,
        offsets: np.ndarray,
    ) -> FloatArray:
        """Accrual-weighted arithmetic index rates over an observation grid."""
        rates = self.simple_rate(curve_name, starts, ends)
        weights, offsets = self._check_observations(rates, weights, offsets)
        return np.add.reduceat(rates * weights, offsets) / np.add.reduceat(weights, offsets)

    @staticmethod
    def _check_observations(
        rates: FloatArray,
        weights: FloatArray,
        offsets: np.ndarray,
    ) -> tuple[FloatArray, np.ndarray]:
        weights = np.asarray(weights, dtype=np.float64)
        offsets = np.asarray(offsets, dtype=np.intp)
        if weights.shape != rates.shape:
            raise ValueError("observation weights and rates must share shape.")
        if offsets.ndim != 1 or offsets.size == 0 or offsets[0] != 0:
            raise ValueError("offsets must be a non-empty 1-D array beginning at zero.")
        if np.any(np.diff(offsets) <= 0) or offsets[-1] >= rates.size:
            raise ValueError("offsets must define non-empty observation segments.")
        return weights, offsets

    def par_rate_from_program(
        self,
        program,
        *,
        fixed_legs: Iterable[int],
        floating_legs: Iterable[int],
    ) -> float:
        """Par rate from a program whose fixed coupons are compiled at a unit rate."""
        leg_pv = program.reprice(self.market).leg_pv
        fixed_pv = float(sum(leg_pv[index] for index in fixed_legs))
        floating_pv = float(sum(leg_pv[index] for index in floating_legs))
        if abs(fixed_pv) < 1e-16:
            raise ZeroDivisionError("unit fixed-leg annuity is zero; par rate is undefined.")
        return -floating_pv / fixed_pv

    def par_swap_rate(self, swap: FixedFloatSwap) -> float:
        """Generate the par fixed rate for a resolved fixed-versus-floating swap.

        The ``par_coupon`` measure: the flat fixed coupon that makes the swap's PV zero.

        Raises
        ------
        ValueError
            If the swap does not have both a fixed and a floating leg.
        ZeroDivisionError
            If the fixed-leg annuity is zero.
        """
        from quant_toolkit.finance.instruments.priceable import compile_instruments

        floating = [leg.is_floating for leg in swap]
        if all(floating) or not any(floating):
            raise ValueError("par_swap_rate requires at least one fixed and one floating leg.")
        par = float(compile_instruments([swap]).price(self.market, ["par_coupon"]).get("par_coupon")[0])
        if np.isnan(par):
            raise ZeroDivisionError("unit fixed-leg annuity is zero; par rate is undefined.")
        return par

__all__ = ["RateGenerator"]
