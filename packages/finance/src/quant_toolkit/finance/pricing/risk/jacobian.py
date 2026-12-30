"""Quote Jacobians as :class:`~quant_toolkit.finance.pricing.risk.pillar.PillarRisk`, for risk templates.

The "positions" are the instruments and ``pv`` is their implied quote. Only a market is needed, whether
or not it was calibrated, and the instruments need not be the ones it was calibrated to.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from quant_toolkit.finance.calibration.batch import QuoteBatch
from quant_toolkit.finance.calibration.instruments import CalibrationInstrument
from quant_toolkit.finance.calibration.jacobian import QuoteJacobian
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.pricing.risk.pillar import PillarRisk
from quant_toolkit.finance.pricing.types import Backend


def _label(helper: CalibrationInstrument) -> str:
    return f"{helper.curve} {np.datetime_as_string(np.datetime64(helper.pillar_date, 'D'))}"


def template_jacobian(
    helpers: Sequence[CalibrationInstrument],
    market: MarketContext,
    *,
    curves: Sequence[str] | None = None,
    backend: Backend | None = None,
) -> PillarRisk:
    """``∂implied_k/∂z`` for every helper, over every curve block the helpers touch.

    Parameters
    ----------
    helpers : sequence of CalibrationInstrument
        Rows, in this order.
    market : MarketContext
    curves : sequence of str, optional
        Owning keys to lay the columns out over, in this order.  Every block a helper touches
        must be among them; blocks no helper touches are zero columns.  Default: the touched
        blocks in order of first appearance.
    backend : Backend
        Pin the gradient backend. Omit for automatic selection.

    Returns
    -------
    PillarRisk
        ``values`` is ``J_T`` (K, P); ``pv`` is each helper's implied quote; ``labels`` name the
        rows (``"USD.SOFR.1D 2028-06-01"`` by default).
    """
    helpers = list(helpers)
    if not helpers:
        raise ValueError("template_jacobian needs at least one helper")
    batch = QuoteBatch(helpers, require_quotes=False)
    prepared = QuoteJacobian(batch, market, () if curves is None else curves)
    layout = prepared.layout
    if curves is not None:
        missing = [b for b in layout.blocks if b not in curves]
        if missing:
            raise ValueError(
                f"helpers touch curve blocks {missing} that are not in the template's curves {list(curves)}"
            )

    implied, rows = prepared.evaluate(market, backend)
    out = PillarRisk.from_layout(layout, rows, implied, labels=[_label(h) for h in helpers])
    if curves is not None:
        return out.aligned(tuple(curves), {c: layout.pillar_dates(c) for c in curves})
    return out
