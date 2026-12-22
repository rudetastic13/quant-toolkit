"""Pricing graphs distinguish requestable measures from intermediate calculations."""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import NamedTuple

from quant_toolkit.common.graph import Graph


class Measure(NamedTuple):
    """Units and leading result dimension of a pricing output."""

    unit: str
    axis: str


class PricingGraph(Graph[str]):
    """Register ordinary formulas with a catalog of public outputs."""

    def __init__(self) -> None:
        super().__init__()
        self._measures: dict[str, Measure] = {}
        self.measures: Mapping[str, Measure] = MappingProxyType(self._measures)

    def measure(self, fn: Callable, *, unit: str, axis: str = "instrument") -> None:
        """Publish a calculation under its function name."""
        self.compute(fn)
        self._measures[fn.__name__] = Measure(unit, axis)
