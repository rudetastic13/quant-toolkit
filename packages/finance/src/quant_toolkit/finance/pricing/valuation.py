"""Incremental access to pricing measures for a single market."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

from quant_toolkit.common.graph import Run
from quant_toolkit.finance.pricing.results import FloatArray

if TYPE_CHECKING:
    from quant_toolkit.finance.markets.context import MarketContext


@dataclass(frozen=True, slots=True)
class Valuation:
    """Lazy, reusable pricing results created by an instrument or program's ``valuation`` method.

    Treat the bound market as immutable. Use ``with_market`` for a new scenario.
    Results are read-only arrays with the same axes as ``PricingResult.get``.
    """

    _run: Run[str]
    _measures: frozenset[str]

    def requests(self) -> tuple[str, ...]:
        """List the measures available for incremental pricing."""
        return tuple(sorted(self._measures))

    def _check_measure(self, name: str) -> None:
        if name not in self._measures:
            raise ValueError(
                f"unsupported valuation measure {name!r}, available measures are {', '.join(self.requests())}"
            )

    @overload
    def __getitem__(self, name: str) -> FloatArray: ...

    @overload
    def __getitem__(self, name: tuple[str, ...]) -> dict[str, FloatArray]: ...

    def __getitem__(self, name: str | tuple[str, ...]) -> FloatArray | dict[str, FloatArray]:
        """Return one measure or a dictionary for a tuple of names."""
        if isinstance(name, tuple):
            return self.get(*name)
        self._check_measure(name)
        value = self._run[name]
        value.flags.writeable = False
        return value

    def get(self, *names: str) -> dict[str, FloatArray]:
        """Evaluate missing calculations once and return results in first-requested order."""
        for name in names:
            self._check_measure(name)
        values = self._run.get(*names)
        for value in values.values():
            value.flags.writeable = False
        return values

    def with_market(self, market: MarketContext) -> Valuation:
        """Reuse the program and calculations independent of the changed market."""
        return Valuation(self._run.fork({"market": market}), self._measures)
