"""Assemble market-independent leg specifications into contiguous portfolio columns."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from quant_toolkit.finance.instruments.schedules import ObservationSchedule
from quant_toolkit.finance.pricing.kernels.inputs import NO_CURVE, KernelInputs
from quant_toolkit.finance.pricing.kernels.specs import CouponTerms, LegSpec
from quant_toolkit.finance.pricing.types import RateKind

# Index by the full range of int8 coupon codes, independent of enum declaration order.
_NEEDS_GRID = np.zeros(256, dtype=np.bool_)
_NEEDS_GRID[[kind for kind in RateKind if kind.needs_observation_grid]] = True


class _Flows:
    """Write each leg into its own slice, with principal rows following the coupons."""

    def __init__(self, size: int) -> None:
        self.coupon = CouponTerms.for_flows(size)
        self.pay_dates = np.empty(size, dtype="datetime64[D]")
        self.period_frac = np.empty(size)
        self.sign = np.empty(size)
        self.notional = np.empty(size)
        self.discount_curve = np.empty(size, dtype=np.int64)
        self.proj_curve = np.empty(size, dtype=np.int64)
        self.reset_starts = np.empty(size, dtype="datetime64[D]")
        self.reset_ends = np.empty(size, dtype="datetime64[D]")
        self.is_principal = np.zeros(size, dtype=np.bool_)

    def write(self, leg: LegSpec, start: int, discount: int, projection: int) -> None:
        """Copy payment and reset windows and encode principal as unit-rate fixed cash."""
        ps = leg.payment_schedule
        n = ps.n_periods
        k = leg.principal_amounts.size
        if leg.notional.shape != (n,):
            raise ValueError(
                f"leg notional must have one value per period: expected shape ({n},), got {leg.notional.shape}"
            )
        if leg.principal_dates.shape != (k,) or leg.principal_amounts.shape != (k,):
            raise ValueError("leg principal dates and amounts must be matching one-dimensional arrays")

        rows = slice(start, start + n + k)
        periods = slice(start, start + n)
        principal = slice(periods.stop, rows.stop)
        self.sign[rows] = leg.sign
        self.discount_curve[rows] = discount
        self.proj_curve[rows] = projection
        self.pay_dates[periods] = ps.payment_dates
        self.period_frac[periods] = ps.period_fracs
        self.notional[periods] = leg.notional
        self.coupon.write_leg(leg.coupon, periods, principal)

        obs = leg.observation_schedule
        if obs is not None and obs.n_obs == n:
            self.reset_starts[periods] = obs.fixing_starts
            self.reset_ends[periods] = obs.fixing_ends
        else:
            self.reset_starts[periods] = ps.accrual_starts
            self.reset_ends[periods] = ps.accrual_ends

        if k:
            self.period_frac[principal] = 1.0
            self.is_principal[principal] = True
            self.notional[principal] = leg.principal_amounts
            self.pay_dates[principal] = leg.principal_dates
            self.reset_starts[principal] = leg.principal_dates
            self.reset_ends[principal] = leg.principal_dates


class _ObservationBlock(NamedTuple):
    """A contiguous range of aggregated periods on a leg's observation schedule."""

    schedule: ObservationSchedule
    offsets: np.ndarray
    stop: int


def _observation_blocks(leg: LegSpec, aggregate: NDArray[np.bool_]) -> Iterator[_ObservationBlock]:
    """Keep full grids intact and skip non-aggregated periods on piecewise legs."""
    obs = leg.observation_schedule
    count = np.count_nonzero(aggregate)
    if count == 0:
        if obs is not None and obs.n_obs != aggregate.size:
            raise ValueError("single-fixing coupons require one observation per accrual period")
        return

    offsets = leg.observation_offsets
    if obs is None or offsets is None:
        raise ValueError("compounded/averaged periods require an observation schedule")
    if count == aggregate.size:
        yield _ObservationBlock(obs, offsets, obs.n_obs)
        return

    first = 0
    changes = np.flatnonzero(aggregate[1:] != aggregate[:-1]) + 1
    for end in [*changes.tolist(), aggregate.size]:
        if aggregate[first]:
            stop = int(offsets[end]) if end < aggregate.size else obs.n_obs
            yield _ObservationBlock(obs, offsets[first:end], stop)
        first = end


class _Observations:
    """Pack fixing windows and map each aggregated period to its portfolio flow."""

    def __init__(self, legs: Sequence[LegSpec], leg_offsets: NDArray[np.intp], kinds: NDArray[np.int8]) -> None:
        aggregate = _NEEDS_GRID[kinds]
        self.flows = aggregate.nonzero()[0]
        blocks: list[_ObservationBlock] = []
        for leg, start in zip(legs, leg_offsets, strict=True):
            periods = slice(start, start + leg.payment_schedule.n_periods)
            blocks.extend(_observation_blocks(leg, aggregate[periods]))

        size = sum(block.stop - int(block.offsets[0]) for block in blocks)
        self.starts = np.empty(size, dtype="datetime64[D]")
        self.ends = np.empty(size, dtype="datetime64[D]")
        self.weights = np.empty(size)
        self.offsets = np.empty(self.flows.size, dtype=np.intp)
        self.plain_daily = np.empty(self.flows.size, dtype=np.bool_)

        row = fixing = 0
        for schedule, offsets, stop in blocks:
            left = int(offsets[0])
            windows = slice(fixing, fixing + stop - left)
            rows = slice(row, row + offsets.size)
            self.starts[windows] = schedule.fixing_starts[left:stop]
            self.ends[windows] = schedule.fixing_ends[left:stop]
            self.weights[windows] = schedule.weights[left:stop]
            self.offsets[rows] = offsets + (fixing - left)
            self.plain_daily[rows] = schedule.plain_daily
            row, fixing = rows.stop, windows.stop


def compile_portfolio(legs: Sequence[LegSpec]) -> KernelInputs:
    """Compile signed legs in portfolio order, assigning curve ids on first use."""
    offsets = np.empty(len(legs), dtype=np.intp)
    instruments = np.empty(len(legs), dtype=np.intp)
    size = 0
    max_instrument = -1
    for i, leg in enumerate(legs):
        offsets[i] = size
        instruments[i] = leg.instrument
        size += leg.n_flows
        max_instrument = max(max_instrument, leg.instrument)

    curves: dict[str, int] = {}
    flows = _Flows(size)
    for leg, start in zip(legs, offsets, strict=True):
        discount = curves.setdefault(leg.discount_curve, len(curves))
        name = leg.projection_curve
        projection = NO_CURVE if name is None else curves.setdefault(name, len(curves))
        flows.write(leg, int(start), discount, projection)

    # Fixed coupons and principal payments never project, even on a floating leg.
    kinds = flows.coupon.rate_kind
    flows.proj_curve[kinds == RateKind.Fixed] = NO_CURVE
    observations = _Observations(legs, offsets, kinds)
    return KernelInputs(
        pay_dates=flows.pay_dates,
        period_frac=flows.period_frac,
        sign=flows.sign,
        notional=flows.notional,
        **vars(flows.coupon),
        discount_curve=flows.discount_curve,
        proj_curve=flows.proj_curve,
        reset_starts=flows.reset_starts,
        reset_ends=flows.reset_ends,
        is_principal=flows.is_principal,
        leg_offsets=offsets,
        leg_instrument=instruments,
        n_instruments=int(max_instrument) + 1,
        obs_starts=observations.starts,
        obs_ends=observations.ends,
        obs_w=observations.weights,
        obs_offsets=observations.offsets,
        obs_flow=observations.flows,
        obs_proj_curve=flows.proj_curve[observations.flows],
        obs_plain_daily=observations.plain_daily,
        curve_names=list(curves),
    )
