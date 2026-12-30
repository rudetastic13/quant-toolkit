"""Choose a gradient engine from a program's prepared pricing engines."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from quant_toolkit.finance.pricing.engines.protocol import DifferentiableEngine, GradientMethod, PricingEngine
from quant_toolkit.finance.pricing.engines.registry import program_class
from quant_toolkit.finance.pricing.kernels.inputs import KernelInputs
from quant_toolkit.finance.pricing.types import Backend

if TYPE_CHECKING:
    from quant_toolkit.finance.markets.context import MarketContext


class PreparedEngine(NamedTuple):
    """Engine and optional native gradient capability, checked once at preparation."""

    backend: Backend
    engine: PricingEngine
    native: DifferentiableEngine | None

    @classmethod
    def build(cls, inputs: KernelInputs, market: MarketContext, backend: Backend) -> PreparedEngine:
        """Build the registered engine for the current market geometry."""
        engine = program_class(backend)(inputs, market)
        return cls(backend, engine, engine if isinstance(engine, DifferentiableEngine) else None)


def select_gradient_engine(
    prepare: Callable[[MarketContext, Backend], PreparedEngine],
    market: MarketContext,
    pricing: Backend,
    pin: Backend | None,
    method: GradientMethod = "auto",
) -> PreparedEngine:
    """Honor explicit pins and otherwise try the pricing backend followed by Numba.

    A forced finite difference uses the selected pricing or pinned engine. Only
    missing native capability permits fallback. Engine errors propagate to the caller.
    """
    if method not in ("auto", "native", "finite_difference"):
        raise ValueError(f"unknown gradient method {method!r}")
    selected = prepare(market, pricing if pin is None else Backend(pin))
    if method == "finite_difference" or selected.native is not None:
        return selected
    if pin is None and selected.backend != Backend.Numba:
        candidate = prepare(market, Backend.Numba)
        if candidate.native is not None:
            return candidate
    if method == "native":
        raise NotImplementedError(f"no native gradient available for {selected.backend.name}")
    return selected
