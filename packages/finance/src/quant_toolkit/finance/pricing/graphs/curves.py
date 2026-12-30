"""Curve risk calculations shared by leg, futures and swaption graphs."""

from quant_toolkit.common.graph import View
from quant_toolkit.finance.pricing.graphs.pricing import PricingGraph
from quant_toolkit.finance.pricing.pricers import curve_measures as curves


def add_curve_measures(graph: PricingGraph) -> None:
    """Attach risk to a product's value and pillar gradient before freezing its graph."""
    graph.compute(curves.bound_template)
    graph.compute(curves.curve_groups)
    graph.compute(curves.reported_gradient)
    graph.measure(curves.zero_ladder, unit="currency_per_rate")
    graph.measure(curves.dv01, unit="currency_per_bp")

    @graph.node(
        "parallel_gamma", "market", "pillar_gradient", "curve_groups", "bound_template", "reported_gradient", "settings"
    )
    def parallel_gamma(view: View[str]) -> curves.ParallelGamma:
        return curves.parallel_gamma(
            view["market"],
            view["pillar_gradient"],
            view["curve_groups"],
            view["bound_template"],
            view["reported_gradient"],
            view["settings"],
            lambda market: view.fork({"market": market})["pillar_gradient"],
        )

    graph.measure(curves.gamma_1bp, unit="currency_per_bp_squared")
    graph.measure(curves.gamma_ladder, unit="currency_per_bp_squared")
