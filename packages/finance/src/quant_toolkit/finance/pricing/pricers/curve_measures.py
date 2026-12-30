"""Default curve selection, DV01 and parallel gamma for compiled pricing programs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from quant_toolkit.finance.pricing.kernels.inputs import KernelInputs

if TYPE_CHECKING:
    from quant_toolkit.finance.markets.context import MarketContext
    from quant_toolkit.finance.pricing.engines import GradientResult
    from quant_toolkit.finance.pricing.pricers.base import PricingProgram
    from quant_toolkit.finance.pricing.pricers.protocol import PillarGradient
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk
    from quant_toolkit.finance.pricing.risk.template import BoundRiskTemplate, QuoteRisk


def position_curves(inputs: KernelInputs) -> list[str | None]:
    """The curve each instrument's ``dv01`` reports against by default.

    Parameters
    ----------
    inputs : KernelInputs

    Returns
    -------
    list of (str or None), length n_instruments
        The instrument's projection curve; its discount curve when it projects off nothing (a
        fixed-only deposit); ``None`` when its legs project off several curves (a basis swap),
        where only an explicit ``curve=`` is unambiguous.
    """
    counts = np.diff(np.append(inputs.leg_offsets, inputs.n_flows))
    owners = np.repeat(inputs.leg_instrument, counts)
    projecting = inputs.proj_curve >= 0

    # A position has an unambiguous curve exactly when its smallest and largest ids agree.
    def limits(rows: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        low = np.full(inputs.n_instruments, len(inputs.curve_names), dtype=np.intp)
        high = np.full(inputs.n_instruments, -1, dtype=np.intp)
        np.minimum.at(low, rows, ids)
        np.maximum.at(high, rows, ids)
        return low, high

    low, high = limits(owners[projecting], inputs.proj_curve[projecting])
    fixed = high < 0
    if fixed.any():
        discount_low, discount_high = limits(owners, inputs.discount_curve)
        low[fixed] = discount_low[fixed]
        high[fixed] = discount_high[fixed]
    return [inputs.curve_names[i] if i == j else None for i, j in zip(low, high, strict=True)]


def curve_rows(inputs: KernelInputs) -> dict[str, np.ndarray]:
    """Group positions by default reporting curve, omitting ambiguous positions."""
    groups: dict[str, list[int]] = {}
    for row, name in enumerate(position_curves(inputs)):
        if name is not None:
            groups.setdefault(name, []).append(row)
    return {name: np.asarray(rows, dtype=np.intp) for name, rows in groups.items()}


class CurveGroup(NamedTuple):
    """Position rows, owning parameter block and optional template quote columns."""

    rows: np.ndarray
    block: str
    columns: list[int] | None


def bound_template(market: MarketContext, settings: dict, adjoint: GradientResult) -> BoundRiskTemplate | None:
    """Bind the requested template once for this market and gradient backend."""
    template = settings.get("template")
    if template is None:
        return None
    if not hasattr(template, "quote_risk"):
        return template.bind(market, backend=adjoint.backend)
    if template.matches(market):
        return template
    return template.template.bind(market, backend=adjoint.backend)


def curve_groups(
    leg_program: PricingProgram, settings: dict, adjoint: GradientResult, bound_template: BoundRiskTemplate | None
) -> tuple[CurveGroup, ...]:
    """Resolve default or explicitly selected curve blocks for DV01 and gamma.

    Positions with an unavailable default remain NaN. An explicit selection
    must resolve to a block and, when using a template, at least one quote.
    """
    if not leg_program.n_positions:
        return ()
    chosen = settings.get("curve")
    groups = leg_program.curve_rows if chosen is None else {chosen: np.arange(leg_program.n_positions)}
    resolved = []
    for name, rows in groups.items():
        try:
            block = adjoint.layout.block_of(name)
        except KeyError:
            if chosen is not None:
                raise
            continue
        columns = None
        if bound_template is not None:
            helpers = bound_template.template.instruments
            columns = [i for i, helper in enumerate(helpers) if helper.curve in (name, block)]
            if not columns:
                if chosen is not None:
                    raise KeyError(f"the template has no quote on '{name}'")
                continue
        resolved.append(CurveGroup(rows, block, columns))
    return tuple(resolved)


def ladder(
    adjoint: GradientResult, values: np.ndarray, value: np.ndarray, bound: BoundRiskTemplate | None
) -> PillarRisk | QuoteRisk:
    """Label a gradient with the pricing value, optionally mapping it to quote space."""
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

    pillar = PillarRisk.from_layout(adjoint.layout, values, value)
    return pillar if bound is None else bound.quote_risk(pillar)


def reported_gradient(
    pillar_gradient: PillarGradient, bound_template: BoundRiskTemplate | None
) -> PillarGradient | QuoteRisk:
    """Share the quote transformation across measures, leaving raw pillar arrays unlabelled."""
    if bound_template is None:
        return pillar_gradient
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

    return bound_template.quote_risk(
        PillarRisk.from_layout(pillar_gradient.layout, pillar_gradient.values, pillar_gradient.value)
    )


def zero_ladder(
    reported_gradient: PillarGradient | QuoteRisk, value: np.ndarray, bound_template: BoundRiskTemplate | None
) -> PillarRisk | QuoteRisk:
    """Label total curve sensitivity with the requested pricing engine's value."""
    if bound_template is not None:
        return reported_gradient
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

    return PillarRisk.from_layout(reported_gradient.layout, reported_gradient.values, value)


def dv01(reported_gradient: PillarGradient | QuoteRisk, curve_groups: tuple[CurveGroup, ...]) -> np.ndarray:
    """Change in value for +1 bp on the selected curve's zero pillars or template quotes."""
    values = reported_gradient.values
    out = np.full(values.shape[0], np.nan)
    for rows, block, columns in curve_groups:
        if columns is None:
            out[rows] = values[rows, reported_gradient.layout.block_slice(block)].sum(axis=1) * 1e-4
        else:
            out[rows] = values[np.ix_(rows, columns)].sum(axis=1) * 1e-4
    return out


def _quote_move(bound: Any, market: Any, columns: list[int], size: float) -> Any:
    """``market`` with every template quote in ``columns`` moved by ``size``."""
    move = bound.transfer[:, columns].sum(axis=1) * size
    out = market
    for curve in bound.curves:
        shift = move[bound.slice(curve)]
        if np.any(shift != 0.0):
            out = out.bump(curve, shift)
    return out


class ParallelGamma(NamedTuple):
    """Per-position gamma and the corresponding change in each pillar's DV01."""

    scalar: np.ndarray
    ladder: PillarRisk | QuoteRisk


def parallel_gamma(
    market: MarketContext,
    base: PillarGradient,
    groups: tuple[CurveGroup, ...],
    bound: BoundRiskTemplate | None,
    at_base: PillarGradient | QuoteRisk,
    settings: dict,
    shocked_gradient: Callable[[MarketContext], PillarGradient],
) -> ParallelGamma:
    """Central difference of curve gradients for one parallel basis point.

    Evaluate two market forks per curve. With a template the move is in quote
    space. Rebinding the template at each bump includes the curvature of the
    quote-to-pillar map. The default freezes that map at the base market.
    """
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

    step = float(settings.get("gamma_step", 1e-5))
    if step <= 0.0:
        raise ValueError("gamma_step must be positive")
    if base.method == "finite_difference":
        raise NotImplementedError("parallel gamma requires native gradients to avoid nested finite differences")

    rebind = bool(settings.get("rebind_template", False))
    n = base.values.shape[0]
    scale = 1e-8 / (2.0 * step)

    def pillar(gradient: PillarGradient) -> Any:
        return PillarRisk.from_layout(gradient.layout, gradient.values, gradient.value)

    scalar = np.full(n, np.nan)
    if bound is None:
        ladder = np.full(base.values.shape, np.nan)
    else:
        fields = {
            "values": at_base.values,
            "unexplained": at_base.unexplained,
            "rebucketed": at_base.rebucketed,
            "pillar_parallel": at_base.pillar_parallel,
            "template_parallel": at_base.template_parallel,
        }
        fields = {key: np.full(np.shape(value), np.nan) for key, value in fields.items()}
        uncovered = {key: np.full(value.shape, np.nan) for key, value in at_base.uncovered.items()}

    for rows, block, columns in groups:
        if columns is None:
            up = shocked_gradient(market.bump(block, step)).values
            down = shocked_gradient(market.bump(block, -step)).values
            ladder[rows] = (up[rows] - down[rows]) * scale
            scalar[rows] = ladder[rows, base.layout.block_slice(block)].sum(axis=1)
            continue
        market_up, market_down = _quote_move(bound, market, columns, step), _quote_move(bound, market, columns, -step)
        bound_up = bound.template.bind(market_up, backend=base.backend) if rebind else bound
        bound_down = bound.template.bind(market_down, backend=base.backend) if rebind else bound
        risk_up = bound_up.quote_risk(pillar(shocked_gradient(market_up)))
        risk_down = bound_down.quote_risk(pillar(shocked_gradient(market_down)))
        for key, out in fields.items():
            out[rows] = (getattr(risk_up, key)[rows] - getattr(risk_down, key)[rows]) * scale
        for key, out in uncovered.items():
            out[rows] = (risk_up.uncovered[key][rows] - risk_down.uncovered[key][rows]) * scale
        scalar[rows] = fields["values"][np.ix_(rows, columns)].sum(axis=1)

    if bound is None:
        return ParallelGamma(scalar, PillarRisk.from_layout(base.layout, ladder, base.value))
    return ParallelGamma(scalar, replace(at_base, uncovered=uncovered, **fields))


def gamma_1bp(parallel_gamma: ParallelGamma) -> np.ndarray:
    """Change in DV01 per position for a parallel +1 bp move of the selected curve."""
    return parallel_gamma.scalar


def gamma_ladder(parallel_gamma: ParallelGamma) -> PillarRisk | QuoteRisk:
    """Change in each pillar or quote DV01 for the same +1 bp move."""
    return parallel_gamma.ladder
