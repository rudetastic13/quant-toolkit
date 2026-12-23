"""Prepared cashflow engines and their optional native gradient capability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import numpy as np

from quant_toolkit.finance.pricing.engines.layout import ParamLayout
from quant_toolkit.finance.pricing.kernels.inputs import KernelResult
from quant_toolkit.finance.pricing.types import Backend

if TYPE_CHECKING:
    from quant_toolkit.finance.markets.context import MarketContext

GradientMethod = Literal["auto", "native", "finite_difference"]


@runtime_checkable
class PricingEngine(Protocol):
    """One portfolio prepared for compatible market scenarios."""

    def compatible(self, market: MarketContext) -> bool: ...
    def reprice(self, market: MarketContext) -> KernelResult: ...


@runtime_checkable
class DifferentiableEngine(PricingEngine, Protocol):
    """Engine returning primal values and curve risk together."""

    def value_and_grad(self, market: MarketContext) -> GradientResult: ...


@dataclass(frozen=True)
class GradientResult:
    """Base values and unscaled derivatives with respect to owned curve parameters.

    Cashflow arrays have shape (n_flows, n_params), instrument arrays
    (n_instruments, n_params). Both roles use the same ParamLayout.
    """

    primal: KernelResult
    cashflow_index_gradient: np.ndarray
    cashflow_funding_gradient: np.ndarray
    instrument_index_gradient: np.ndarray
    instrument_funding_gradient: np.ndarray
    layout: ParamLayout
    method: Literal["native", "finite_difference"] = "native"
    backend: Backend = Backend.Numba  # preserve the original NumbaAdjointResult constructor

    @property
    def curve_names(self) -> tuple[str, ...]:
        return tuple(self.layout.column_maps)

    def curve_slice(self, curve_name: str) -> slice:
        """Columns of the block ``curve_name`` reports under: its own block when it owns parameters
        (``USD.FEDFUND.1D`` → its spread), otherwise the block owning its atom (``USD.STDCSA`` → SOFR)."""
        return self.layout.block_slice(curve_name)

    @property
    def instrument_total_gradient(self) -> np.ndarray:
        return self.instrument_index_gradient + self.instrument_funding_gradient

    def cashflow_gradient(self, curve_name: str, *, role: str = "total") -> np.ndarray:
        sl = self.curve_slice(curve_name)
        if role == "index":
            return self.cashflow_index_gradient[:, sl]
        if role == "funding":
            return self.cashflow_funding_gradient[:, sl]
        if role == "total":
            return self.cashflow_index_gradient[:, sl] + self.cashflow_funding_gradient[:, sl]
        raise ValueError("role must be 'index', 'funding', or 'total'")

    def instrument_gradient(self, curve_name: str, *, role: str = "total") -> np.ndarray:
        sl = self.curve_slice(curve_name)
        if role == "index":
            return self.instrument_index_gradient[:, sl]
        if role == "funding":
            return self.instrument_funding_gradient[:, sl]
        if role == "total":
            return self.instrument_index_gradient[:, sl] + self.instrument_funding_gradient[:, sl]
        raise ValueError("role must be 'index', 'funding', or 'total'")
