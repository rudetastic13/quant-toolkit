"""Leg graphs share the same calculators across forward and adjoint pricing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from quant_toolkit.finance.pricing.calculators import legs
from quant_toolkit.finance.pricing.graphs.curves import add_curve_measures
from quant_toolkit.finance.pricing.graphs.pricing import PricingGraph, kernel_graph
from quant_toolkit.finance.pricing.kernels.inputs import KernelResult
from quant_toolkit.finance.pricing.pricers.curve_measures import ladder
from quant_toolkit.finance.pricing.pricers.protocol import PillarGradient
from quant_toolkit.finance.pricing.results import CashflowReport

if TYPE_CHECKING:
    from quant_toolkit.finance.pricing.pricers.base import PricingProgram


def build_leg_graph(*, use_adjoint: bool = False) -> PricingGraph:
    """Freeze a reusable graph without binding a specific program or market."""
    graph = kernel_graph(use_adjoint=use_adjoint)

    @graph.compute
    def geometry(program: PricingProgram) -> legs.CouponGeometry:
        return program.coupon_geometry

    def cashflows(program: PricingProgram, kernel: KernelResult) -> CashflowReport:
        return CashflowReport.from_kernel(program.inputs, kernel, program.flow_legs)

    def par_spread(program: PricingProgram, kernel: KernelResult):
        return legs.par_spread(program.inputs, program.spread_legs, kernel)

    graph.compute(legs.fixed_coupons)
    graph.measure(legs.pv, unit="currency")
    graph.measure(legs.leg_pvs, unit="currency", axis="leg")
    graph.measure(cashflows, unit="report", axis="flow")
    graph.measure(legs.annuity, unit="currency")
    graph.measure(legs.pv01, unit="currency_per_bp")
    graph.measure(legs.par_coupon, unit="decimal_rate")
    graph.measure(par_spread, unit="decimal_rate")
    if use_adjoint:
        _add_risk(graph)
    graph.freeze()
    return graph


def _add_risk(graph: PricingGraph) -> None:
    """Share the adjoint across projection, funding and total curve risk."""

    @graph.compute
    def value(pv):
        return pv

    @graph.compute
    def pillar_gradient(adjoint) -> PillarGradient:
        return PillarGradient(
            adjoint.layout,
            adjoint.instrument_total_gradient,
            adjoint.primal.instrument_pv,
            adjoint.backend,
            adjoint.method,
        )

    def index_ladder(adjoint, pv, bound_template):
        return ladder(adjoint, adjoint.instrument_index_gradient, pv, bound_template)

    def funding_ladder(adjoint, pv, bound_template):
        return ladder(adjoint, adjoint.instrument_funding_gradient, pv, bound_template)

    add_curve_measures(graph)
    graph.measure(index_ladder, unit="currency_per_rate")
    graph.measure(funding_ladder, unit="currency_per_rate")


LEG_GRAPH = build_leg_graph()
ADJOINT_LEG_GRAPH = build_leg_graph(use_adjoint=True)
