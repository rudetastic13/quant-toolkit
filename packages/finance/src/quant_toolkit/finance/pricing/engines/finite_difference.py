"""Central differences of cashflow rates and payment discount factors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from quant_toolkit.finance.pricing.engines.layout import ParamLayout
from quant_toolkit.finance.pricing.engines.protocol import GradientResult, PricingEngine
from quant_toolkit.finance.pricing.engines.registry import program_class
from quant_toolkit.finance.pricing.kernels.inputs import KernelInputs, KernelResult
from quant_toolkit.finance.pricing.types import Backend

if TYPE_CHECKING:
    from quant_toolkit.finance.markets.context import MarketContext


def _columns(result: KernelResult) -> tuple[np.ndarray, np.ndarray]:
    """Check that the engine exposes the two factors needed for the product rule."""
    if result.rate is None or result.df is None:
        raise NotImplementedError("finite differences require per-flow rate and df from the pricing engine")
    return result.rate, result.df


def finite_difference(
    inputs: KernelInputs,
    market: MarketContext,
    engine: PricingEngine,
    backend: Backend,
    *,
    step: float = 1e-5,
) -> GradientResult:
    """Differentiate in absolute parameter units with two reprices per owned column.

    Differentiate the two factors separately even when they share a curve.
    Each shock reaches all aliases and composites through MarketContext.bump.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("finite difference step must be finite and positive")
    primal = engine.reprice(market)
    rate, df = _columns(primal)
    layout = ParamLayout.build(market, inputs.curve_names)
    index = np.empty((inputs.n_flows, layout.n_params), dtype=np.float64)
    funding = np.empty_like(index)
    scale = inputs.sign * inputs.notional * inputs.period_frac / (2.0 * step)
    rate_scale = scale * df
    df_scale = scale * rate

    def columns(shocked: MarketContext) -> tuple[np.ndarray, np.ndarray]:
        prepared = engine if engine.compatible(shocked) else program_class(backend)(inputs, shocked)
        return _columns(prepared.reprice(shocked))

    for owner in layout.blocks:
        block = layout.block_slices[owner]
        shift = np.zeros(block.stop - block.start)
        for k in range(shift.size):
            shift[k] = step
            up_rate, up_df = columns(market.bump(owner, shift))
            down_rate, down_df = columns(market.bump(owner, -shift))
            shift[k] = 0.0
            col = block.start + k
            index[:, col] = rate_scale * (up_rate - down_rate)
            funding[:, col] = df_scale * (up_df - down_df)

    def aggregate(rows: np.ndarray) -> np.ndarray:
        totals = np.zeros((inputs.n_instruments, layout.n_params))
        np.add.at(totals, inputs.leg_instrument, np.add.reduceat(rows, inputs.leg_offsets, axis=0))
        return totals

    return GradientResult(
        primal,
        index,
        funding,
        aggregate(index),
        aggregate(funding),
        layout,
        method="finite_difference",
        backend=backend,
    )
