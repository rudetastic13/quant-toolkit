"""Pricing graphs distinguish requestable measures from intermediate calculations."""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

from quant_toolkit.common.graph import Graph, Run
from quant_toolkit.finance.pricing.types import Backend


class Measure(NamedTuple):
    """Units and leading result dimension of a pricing output."""

    unit: str
    axis: str


class PricingGraph(Graph[str]):
    """Register ordinary formulas with a catalog of public outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.result_fields: frozenset[str] = frozenset()
        self._measures: dict[str, Measure] = {}
        self.measures: Mapping[str, Measure] = MappingProxyType(self._measures)

    def measure(self, fn: Callable, *, unit: str, axis: str = "instrument") -> None:
        """Publish a calculation under its function name."""
        self.compute(fn)
        self._measures[fn.__name__] = Measure(unit, axis)

    def result_field(self, name: str, *, unit: str) -> None:
        """Publish one field of a product whose kernel computes several measures together."""

        @self.node(name, "prices")
        def read(view):
            return view["prices"].get(name)

        self.result_fields = self.result_fields | {name}
        self._measures[name] = Measure(unit, "instrument")

    def run(
        self,
        program: Any,
        market: Any,
        *,
        backend: Backend | None = None,
        gradient_backend: Backend | None = None,
        settings: Mapping[str, Any] | None = None,
        profile: bool = False,
    ) -> Run[str]:
        """Bind a compiled product and its market to a pricing graph."""
        return Run(
            self,
            {
                "program": program,
                "market": market,
                "backend": backend,
                "gradient_backend": gradient_backend,
                "settings": settings or {},
            },
            profile=profile,
        )


def kernel_graph(*, use_adjoint: bool, wrapped: bool = False) -> PricingGraph:
    """Start a product graph with the appropriate provider of the leg kernel.

    The forward graph never differentiates. The adjoint graph reuses the primal
    for a matching backend, preserving separate forward and risk backend choices.
    """
    graph = PricingGraph()
    for name in ("program", "market", "backend", "gradient_backend", "settings"):
        graph.input(name)

    @graph.compute
    def leg_program(program):
        return program.program if wrapped else program

    if use_adjoint:

        @graph.compute
        def adjoint(leg_program, market, backend, gradient_backend):
            return leg_program.gradient(market, backend=gradient_backend, pricing_backend=backend)

        @graph.compute
        def kernel(leg_program, market, backend, adjoint):
            return leg_program.pricing_kernel(market, adjoint, backend)
    else:

        @graph.compute
        def adjoint():
            return None

        @graph.compute
        def kernel(leg_program, market, backend):
            return leg_program.reprice(market, backend=backend)

    return graph
