"""Graphs for products whose underlying legs supply rates, discounting and sensitivities."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Sequence

from quant_toolkit.finance.pricing.graphs.curves import add_curve_measures
from quant_toolkit.finance.pricing.graphs.pricing import PricingGraph, kernel_graph
from quant_toolkit.finance.pricing.pricers.protocol import PillarGradient, resolve_requests

if TYPE_CHECKING:
    from quant_toolkit.finance.markets.context import MarketContext
    from quant_toolkit.finance.pricing.pricers.futures import FuturesProgram
    from quant_toolkit.finance.pricing.pricers.swaption import SwaptionProgram


def build_futures_graph(*, use_adjoint: bool = False) -> PricingGraph:
    """Compute the strip's rate, price and margined P&L together."""
    graph = kernel_graph(use_adjoint=use_adjoint, wrapped=True)

    @graph.compute
    def prices(program: FuturesProgram, kernel, adjoint):
        return program.prices(kernel.rate, adjoint)

    graph.result_field("price", unit="price_points")
    graph.result_field("pnl", unit="currency")
    for name in ("rate", "forward_rate", "convexity"):
        graph.result_field(name, unit="decimal_rate")

    if use_adjoint:

        @graph.compute
        def value(prices):
            return prices.value

        @graph.compute
        def futures_risk(program: FuturesProgram, adjoint):
            return program.risk_from_gradient(adjoint)

        @graph.compute
        def pillar_gradient(adjoint, value, futures_risk) -> PillarGradient:
            return PillarGradient(adjoint.layout, futures_risk.pnl_gradient, value, adjoint.backend, adjoint.method)

        add_curve_measures(graph)
    graph.freeze()
    return graph


def build_swaption_graph(*, use_adjoint: bool = False) -> PricingGraph:
    """Compute option values and Greeks on the underlying unit swaps."""
    graph = kernel_graph(use_adjoint=use_adjoint, wrapped=True)

    if use_adjoint:

        @graph.compute
        def risk_batch(program: SwaptionProgram, market, adjoint):
            return program.evaluate(market, adjoint.primal)

        @graph.compute
        def batch(program: SwaptionProgram, market, kernel, adjoint, risk_batch):
            return risk_batch if kernel is adjoint.primal else program.evaluate(market, kernel)
    else:

        @graph.compute
        def batch(program: SwaptionProgram, market, kernel):
            return program.evaluate(market, kernel)

    @graph.compute
    def prices(program: SwaptionProgram, batch, adjoint):
        return program.prices(batch, adjoint)

    graph.result_field("pv", unit="currency")
    graph.result_field("forward", unit="decimal_rate")
    graph.result_field("annuity", unit="currency")
    graph.result_field("volatility", unit="cube_volatility")
    graph.result_field("greeks", unit="report")
    graph.result_field("delta", unit="currency_per_rate")
    graph.result_field("gamma", unit="currency_per_rate_squared")
    graph.result_field("vega", unit="currency_per_vol")
    graph.result_field("vanna", unit="currency_per_rate_per_vol")
    graph.result_field("volga", unit="currency_per_vol_squared")

    if use_adjoint:

        @graph.compute
        def value(prices):
            return prices.value

        @graph.compute
        def pillar_gradient(program: SwaptionProgram, adjoint, value, risk_batch) -> PillarGradient:
            gradient = program.curve_gradient(adjoint, risk_batch.unit)
            return PillarGradient(adjoint.layout, gradient, value, adjoint.backend, adjoint.method)

        add_curve_measures(graph)
    graph.freeze()
    return graph


def price_product(
    program: FuturesProgram | SwaptionProgram,
    market: MarketContext,
    requests: Sequence[str] | None,
    settings: dict,
    forward: PricingGraph,
    adjoint: PricingGraph,
) -> Any:
    """Return a product's complete kernel result and any extra measures from the same run."""
    asked = resolve_requests(requests, program.measures, forward.result_fields, settings)
    graph = forward if asked <= forward.measures.keys() else adjoint
    run = graph.run(program, market, settings=settings)
    extra = asked - graph.result_fields
    if not extra:
        return run["prices"]
    values = run.get("prices", *sorted(extra))
    prices = values.pop("prices")
    return replace(prices, extras=values)


FUTURES_GRAPH = build_futures_graph()
ADJOINT_FUTURES_GRAPH = build_futures_graph(use_adjoint=True)
SWAPTION_GRAPH = build_swaption_graph()
ADJOINT_SWAPTION_GRAPH = build_swaption_graph(use_adjoint=True)
