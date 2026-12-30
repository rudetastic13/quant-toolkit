"""Default curve selection, DV01 and parallel gamma for compiled pricing programs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from quant_toolkit.finance.pricing.kernels.inputs import KernelInputs

if TYPE_CHECKING:
    from quant_toolkit.finance.pricing.engines.layout import ParamLayout
    from quant_toolkit.finance.pricing.pricers.protocol import MeasureContext, PillarGradient
    from quant_toolkit.finance.pricing.risk.template import BoundRiskTemplate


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


def _curve_groups(
    inputs: KernelInputs, context: MeasureContext, layout: ParamLayout, bound: BoundRiskTemplate | None
) -> Iterator[tuple[np.ndarray, str, list[int] | None]]:
    """Yield position rows, owning parameter block and optional template quote columns.

    An unavailable default leaves the corresponding results at NaN. An explicit curve
    must resolve to a block and, when a template is supplied, at least one quote.
    """
    if not inputs.n_instruments:
        return
    chosen = context.settings.get("curve")
    if "curve_rows" not in context.cache:
        context.cache["curve_rows"] = (
            curve_rows(inputs) if chosen is None else {chosen: np.arange(inputs.n_instruments)}
        )
    for name, rows in context.cache["curve_rows"].items():
        try:
            block = layout.block_of(name)
        except KeyError:
            if chosen is not None:
                raise
            continue
        columns = None
        if bound is not None:
            columns = [i for i, helper in enumerate(bound.template.instruments) if helper.curve in (name, block)]
            if not columns:
                if chosen is not None:
                    raise KeyError(f"the template has no quote on '{name}'")
                continue
        yield rows, block, columns


def dv01_from(
    gradient: PillarGradient, inputs: KernelInputs, market: Any, context: MeasureContext, bp: float = 1e-4
) -> np.ndarray:
    """Parallel DV01 per position: value change for +``bp`` on one curve.

    Without a template that is +``bp`` on every zero pillar of the curve.  With
    ``settings["template"]`` it is +``bp`` on every template quote on the curve.

    Parameters
    ----------
    gradient : PillarGradient
        The program's first-order curve risk.
    inputs : KernelInputs
        The compiled legs, for each position's default curve (:func:`position_curves`).
    market : MarketContext
        What a template is bound to.
    context : MeasureContext
        ``settings["curve"]`` names the curve for every position; without it each position
        reports against its own default.
    bp : float

    Returns
    -------
    ndarray of float64, shape (n_positions,)
        The matching block of the zero ladder (or the matching quotes of the quote ladder),
        summed and scaled.  ``nan`` for a position with no unambiguous default curve, and, under
        a template, for one whose curve has no template quote.

    Raises
    ------
    KeyError
        If ``settings["curve"]`` is not a curve the program reads, or has no template quote.
    """
    n = gradient.values.shape[0]
    bound = context.bound_template(market)
    quote_risk = None
    if bound is not None:
        from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

        quote_risk = bound.quote_risk(PillarRisk.from_layout(gradient.layout, gradient.values, gradient.value)).values
    out = np.full(n, np.nan)
    for rows, block, columns in _curve_groups(inputs, context, gradient.layout, bound):
        if quote_risk is None:
            out[rows] = gradient.values[rows, gradient.layout.block_slice(block)].sum(axis=1) * bp
        else:
            out[rows] = quote_risk[np.ix_(rows, columns)].sum(axis=1) * bp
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


def parallel_gamma(program: Any, inputs: Any, market: Any, context: MeasureContext, bp: float = 1e-4) -> dict:
    """How each position's 01 ladder changes for a +``bp`` parallel move of its curve.

    A central difference of the exact gradient (``program.pillar_gradient``) between two bumped
    markets: two adjoint passes per distinct curve, and no second difference of price.  Computed
    once per ``price`` call and shared by ``gamma_1bp`` and ``gamma_ladder``.

    Without a template the move is +``bp`` on every zero pillar of the curve and the ladder is
    the zero ladder (``H @ 1_c``, Strata's semi-parallel gamma).

    With ``settings["template"]`` the move is +``bp`` on every template quote on the curve and
    the ladder is the quote ladder.  By default the template stays as bound at ``market`` (its
    quote-to-pillar map is frozen), which is the second-order term consistent with a linear
    quote attribution: ``A' H A``.  ``settings["rebind_template"]=True`` rebinds it at each
    bumped market, adding the curvature of the quote-to-pillar map (proportional to the
    position's delta) at the cost of two binds per curve: that is the change the quote DV01
    would actually show after the move.

    Parameters
    ----------
    program : Program
    inputs : KernelInputs
        The compiled legs, for each position's default curve (:func:`position_curves`).
    market : MarketContext
    context : MeasureContext
        ``settings["curve"]`` names the curve for every position; ``settings["gamma_step"]`` is
        the bump (default ``1e-5``, a tenth of a basis point).
    bp : float

    Returns
    -------
    dict
        ``"scalar"`` : ndarray (n_positions,), the ladder summed over the position's own curve
        (its pillars, or its template quotes); ``nan`` where the position has no unambiguous
        curve, or no template quote on it.
        ``"ladder"`` : ``PillarRisk`` or, with a template, ``QuoteRisk``.  Its arrays are already
        per ``bp`` per ``bp``: read ``values``, not ``dv01``.

    Raises
    ------
    KeyError
        If ``settings["curve"]`` is not a curve the program reads, or has no template quote.
    ValueError
        If ``gamma_step`` is not positive.
    """
    if "parallel_gamma" in context.cache:
        return context.cache["parallel_gamma"]
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

    step = float(context.settings.get("gamma_step", 1e-5))
    if step <= 0.0:
        raise ValueError("gamma_step must be positive")
    base = context.gradient(program, market)
    if base.method == "finite_difference":
        raise NotImplementedError("parallel gamma requires native gradients to avoid nested finite differences")
    bound = context.bound_template(market)

    def shocked_gradient(shocked: Any) -> PillarGradient:
        if base.backend is None:
            return program.pillar_gradient(shocked)
        return program.pillar_gradient(shocked, backend=base.backend)

    rebind = bool(context.settings.get("rebind_template", False))
    n = base.values.shape[0]
    scale = bp * bp / (2.0 * step)

    def pillar(gradient: PillarGradient) -> Any:
        return PillarRisk.from_layout(gradient.layout, gradient.values, gradient.value)

    scalar = np.full(n, np.nan)
    if bound is None:
        ladder = np.full(base.values.shape, np.nan)
    else:
        at_base = bound.quote_risk(pillar(base))
        fields = {
            "values": at_base.values,
            "unexplained": at_base.unexplained,
            "rebucketed": at_base.rebucketed,
            "pillar_parallel": at_base.pillar_parallel,
            "template_parallel": at_base.template_parallel,
        }
        fields = {key: np.full(np.shape(value), np.nan) for key, value in fields.items()}
        uncovered = {key: np.full(value.shape, np.nan) for key, value in at_base.uncovered.items()}

    for rows, block, columns in _curve_groups(inputs, context, base.layout, bound):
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
        result = {"scalar": scalar, "ladder": PillarRisk.from_layout(base.layout, ladder, base.value)}
    else:
        result = {"scalar": scalar, "ladder": replace(at_base, uncovered=uncovered, **fields)}
    context.cache["parallel_gamma"] = result
    return result


def gamma_1bp_from(program: Any, inputs: Any, market: Any, context: MeasureContext) -> np.ndarray:
    """Change in ``dv01`` for a +1bp parallel move of the same curve, per position.

    After a parallel move of ``m`` bp, ``dv01`` is about ``dv01 + gamma_1bp * m`` and the value
    change is about ``dv01 * m + 0.5 * gamma_1bp * m**2``.  With a template both the ``dv01`` and
    the move are in the template's quotes.  See :func:`parallel_gamma`.
    """
    return parallel_gamma(program, inputs, market, context)["scalar"]


def gamma_ladder_from(program: Any, inputs: Any, market: Any, context: MeasureContext) -> Any:
    """Change in each pillar's (or template quote's) 01 for a +1bp parallel move of the position's curve.

    A ``PillarRisk``, or a ``QuoteRisk`` with a template.  Its arrays are already per bp per bp,
    so read ``values`` (not ``dv01``); the position's own curve sums to ``gamma_1bp``.  See
    :func:`parallel_gamma`.
    """
    return parallel_gamma(program, inputs, market, context)["ladder"]


def pillar_measure(program: Any, market: Any, context: MeasureContext) -> Any:
    """``zero_ladder`` for any program: its ``pillar_gradient`` as a labelled :class:`PillarRisk`."""
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

    gradient = context.gradient(program, market)
    # A leg program can price on a different backend from the one that supplied the gradient.
    kernel = context.cache.get("kernel")
    value = kernel.instrument_pv if kernel is not None else gradient.value
    return context.ladder(market, PillarRisk.from_layout(gradient.layout, gradient.values, value))
