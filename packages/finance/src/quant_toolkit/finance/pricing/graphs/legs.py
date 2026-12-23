"""Leg graphs share the same calculators across forward and adjoint pricing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant_toolkit.finance.pricing.calculators import legs
from quant_toolkit.finance.pricing.graphs.pricing import PricingGraph
from quant_toolkit.finance.pricing.kernels.inputs import KernelResult

if TYPE_CHECKING:
    from quant_toolkit.finance.pricing.pricers.base import PricingProgram


def build_leg_graph(*, use_adjoint: bool = False) -> PricingGraph:
    """Freeze a reusable graph without binding a specific program or market."""
    graph = PricingGraph()
    graph.input("program")
    graph.input("market")
    graph.input("backend")

    if use_adjoint:

        @graph.compute
        def adjoint(program: PricingProgram, market, backend):
            return program.gradient(market, pricing_backend=backend)

        @graph.compute
        def kernel(program: PricingProgram, market, backend, adjoint) -> KernelResult:
            return program.pricing_kernel(market, adjoint, backend)
    else:

        @graph.compute
        def kernel(program: PricingProgram, market, backend) -> KernelResult:
            return program.reprice(market, backend=backend)

    @graph.compute
    def geometry(program: PricingProgram) -> legs.CouponGeometry:
        return program.coupon_geometry

    graph.compute(legs.fixed_coupons)
    graph.measure(legs.pv, unit="currency")
    graph.measure(legs.leg_pvs, unit="currency", axis="leg")
    graph.measure(legs.annuity, unit="currency")
    graph.measure(legs.pv01, unit="currency_per_bp")
    graph.measure(legs.par_coupon, unit="decimal_rate")
    graph.freeze()
    return graph


LEG_GRAPH = build_leg_graph()
ADJOINT_LEG_GRAPH = build_leg_graph(use_adjoint=True)
