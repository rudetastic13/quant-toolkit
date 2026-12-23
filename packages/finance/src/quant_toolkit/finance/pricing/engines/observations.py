"""Prepare projected daily observations for simple ACT/360 forwards."""

from dataclasses import replace

import numpy as np

from quant_toolkit.finance.dates import DayCountMethod, period_fractions
from quant_toolkit.finance.instruments.enums import MarginTreatment, RateKind
from quant_toolkit.finance.pricing.kernels.inputs import NO_FLOOR, KernelInputs


def telescoped_inputs(inputs: KernelInputs, origin: np.datetime64) -> KernelInputs:
    """Collapse consecutive projected factors within each plain daily compounded coupon.

    A simple forward with weight equal to its projection fraction contributes
    DF(start) / DF(end). Adjacent factors cancel at their shared endpoint.
    Historical rates, mismatched weights and gaps break a run. Period shaping
    still applies to the reduced coupon. The original grid remains available
    for later valuation dates and independent full-grid pricing.
    """
    plain = inputs.obs_plain_daily
    if plain is None or not plain.any():
        return inputs

    flows = inputs.obs_flow
    eligible = (
        plain
        & (inputs.rate_kind[flows] == RateKind.Compounded)
        & (inputs.index_floor[flows] == NO_FLOOR)
        & ((inputs.margin[flows] == MarginTreatment.Exclusive) | (inputs.spread[flows] == 0.0))
        & (inputs.pay_dates[flows] >= origin)
    )
    if not eligible.any():
        return inputs

    starts, ends, offsets = inputs.obs_starts, inputs.obs_ends, inputs.obs_offsets
    tau = period_fractions(DayCountMethod.Actual360, starts, ends)
    projected = (starts >= origin) & (tau > 0.0) & (inputs.obs_w == tau)
    if not eligible.all():
        projected &= np.repeat(eligible, np.diff(np.append(offsets, starts.size)))

    # The projection curve is constant within a period. Always retain the
    # first row of each period, including when consecutive coupons touch.
    keep = np.ones(starts.size, dtype=np.bool_)
    keep[1:] = ~(projected[:-1] & projected[1:] & (ends[:-1] == starts[1:]))
    keep[offsets] = True
    if keep.all():
        return inputs

    first = np.flatnonzero(keep)
    last = np.append(first[1:], starts.size) - 1
    return replace(
        inputs,
        obs_starts=starts[first],
        obs_ends=ends[last],
        obs_w=np.add.reduceat(inputs.obs_w, first),
        obs_offsets=np.searchsorted(first, offsets),
    )
