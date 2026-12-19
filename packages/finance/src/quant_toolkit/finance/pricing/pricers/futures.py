"""SOFR futures pricing through the shared compounded/averaged rate engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Sequence

import numpy as np

from quant_toolkit.common.registry import register_with
from quant_toolkit.finance.instruments.priceable import pricer_registry
from quant_toolkit.finance.instruments.resolution.futures import SofrFuture
from quant_toolkit.finance.products import stir
from quant_toolkit.finance.pricing.engines import select_backend
from quant_toolkit.finance.instruments.resolution.resolver import curve_name, funding_curve_name
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.pricers.legs import leg_spec
from quant_toolkit.finance.pricing.pricers.protocol import (
    PillarGradient,
    declare_measures,
    dv01_from,
    gamma_1bp_from,
    gamma_ladder_from,
    measure,
    on_demand,
    pillar_measure,
    resolve_requests,
)
from quant_toolkit.finance.pricing.results import measures_dict, read_measure
from quant_toolkit.finance.pricing.kernels import compile_portfolio
from quant_toolkit.finance.pricing.types import Backend


@dataclass(frozen=True)
class FuturesPricingResult:
    """Model rate/price and variation-margin P&L for a futures strip.

    ``model_rate`` is the futures rate: ``forward_rate`` (the curve's rate over the reference
    period) plus ``convexity`` (each contract's quoted adjustment, an input on ``SofrFuture``).
    """

    model_rate: np.ndarray
    model_price: np.ndarray
    pnl: np.ndarray
    forward_rate: np.ndarray
    convexity: np.ndarray
    extras: dict[str, Any] = field(default_factory=dict)   # on-demand measures, by request name

    fields: ClassVar[dict[str, str]] = {
        "rate": "model_rate", "price": "model_price", "pnl": "pnl",
        "forward_rate": "forward_rate", "convexity": "convexity",
    }

    def get(self, measure: str):
        """Measure by request name; ``None`` if a future does not answer it."""
        return read_measure(self, self.fields, measure)

    def as_dict(self, measures=None) -> dict[str, Any]:
        """``{request name: value}``; see :func:`measures_dict`."""
        return measures_dict(self, self.fields, measures)

    @property
    def value(self) -> np.ndarray:
        """Margined P&L per contract, 0 where there is no entry price: the number risk differentiates."""
        return np.where(np.isnan(self.pnl), 0.0, self.pnl)


@dataclass(frozen=True)
class FuturesRiskResult:
    """Per-contract sensitivities to non-origin zero-rate pillars."""

    rate_gradient: np.ndarray
    price_gradient: np.ndarray
    pnl_gradient: np.ndarray


class FuturesProgram:
    """Compiled strip whose one flow per instrument yields its settlement rate.

    Each future's reference period is one unit-notional leg (see ``SofrFuture.legs``),
    lowered by the same ``leg_spec`` as every other leg.
    """

    measures = declare_measures(FuturesPricingResult.fields)

    def __init__(self, futures: list[SofrFuture], backend: Backend):
        if not futures:
            raise ValueError("FuturesPricer requires at least one future")
        self.futures = tuple(futures)
        legs = []
        for inst, future in enumerate(futures):
            discount = funding_curve_name(future.currency, future.funding_id)
            projection = curve_name(future.currency, future.index_name)
            for leg, sign in future.legs:
                legs.append(leg_spec(leg, sign, discount, projection, inst))
        self.program = PricingProgram(compile_portfolio(legs), backend=backend)

    @property
    def n_positions(self) -> int:
        return len(self.futures)

    def price(self, market, requests: Sequence[str] | None = None, **settings) -> FuturesPricingResult:
        """Model rate, model price, P&L, forward rate and convexity adjustment per contract.

        ``requests`` is checked against the known vocabulary; those five come from one pass and
        are always populated.  ``zero_ladder`` (the P&L gradient as a :class:`PillarRisk`) runs
        the Numba adjoint and is computed only when named.
        """
        asked = resolve_requests(requests, self.measures, FuturesPricingResult.fields)
        raw = self.program.reprice(market)
        convexity = np.array([future.convexity for future in self.futures], dtype=np.float64)
        rate = raw.rate + convexity
        price = 100.0 * (1.0 - rate)
        pnl = np.full(rate.shape, np.nan, dtype=np.float64)
        for i, future in enumerate(self.futures):
            if future.entry_price is not None:
                pnl[i] = (
                    (price[i] - future.entry_price)
                    / 0.01
                    * future.point_value
                    * future.contracts
                )
        result = FuturesPricingResult(
            model_rate=rate, model_price=price, pnl=pnl, forward_rate=raw.rate, convexity=convexity
        )
        result.extras.update(on_demand(self, market, asked, settings=settings))
        return result

    def risk(self, market, curve: str | None = None) -> FuturesRiskResult:
        """Analytic rate, price, and P&L gradients from the Numba projection adjoint.

        Over the block ``curve`` reports under, or over every parameter block of the prepared
        program when ``curve`` is ``None`` (the layout is ``self.program.prepare(market,
        backend=Backend.Numba).layout``).  Always runs on the Numba adjoint regardless of the
        reprice backend (numpy has no analytic adjoint).  An expired contract (settled before the
        origin) has a zero gradient.
        """
        numba_program = self.program.prepare(market, backend=Backend.Numba)
        adjoint = numba_program.value_and_grad(market)
        flow_grad = adjoint.cashflow_index_gradient if curve is None else adjoint.cashflow_gradient(curve, role="index")
        ki = self.program.inputs
        discount = adjoint.primal.df  # zero for an expired flow: its gradient row is zero too
        scale = ki.period_frac * discount
        live = scale != 0.0
        rate_grad = np.zeros_like(flow_grad)
        rate_grad[live] = flow_grad[live] / scale[live][:, None]
        price_grad = -100.0 * rate_grad
        pnl_grad = np.empty_like(price_grad)
        for i, future in enumerate(self.futures):
            pnl_grad[i] = price_grad[i] / 0.01 * future.point_value * future.contracts
        return FuturesRiskResult(rate_grad, price_grad, pnl_grad)

    def pillar_gradient(self, market) -> PillarGradient:
        """Margined P&L gradient over every curve parameter (no discounting)."""
        numba = self.program.prepare(market, backend=Backend.Numba)
        return PillarGradient(numba.layout, self.risk(market).pnl_gradient, self.price(market).value)


measure(FuturesProgram, "zero_ladder")(pillar_measure)


@measure(FuturesProgram, "dv01")
def _dv01(program, market, context):
    """Change in margined P&L for +1bp on every zero pillar of one curve; see :func:`dv01_from`."""
    return dv01_from(context.gradient(program, market), program.program.inputs, market, context)


@measure(FuturesProgram, "gamma_1bp")
def _gamma_1bp(program, market, context):
    """Change in ``dv01`` for a +1bp parallel move of the same curve; see :func:`gamma_1bp_from`."""
    return gamma_1bp_from(program, program.program.inputs, market, context)


@measure(FuturesProgram, "gamma_ladder")
def _gamma_ladder(program, market, context):
    """Per-pillar change in 01 for that move; see :func:`gamma_ladder_from`."""
    return gamma_ladder_from(program, program.program.inputs, market, context)


@register_with(pricer_registry, stir.SofrFuture, overwrite=True)
@register_with(pricer_registry, SofrFuture, overwrite=True)
class FuturesPricer:
    # Numpy is the always-available reference (numba is optional); pass Backend.Numba for
    # the fused hot path.  risk() uses the Numba adjoint either way.
    default_backend = Backend.Numpy

    def compile(self, futures: list[SofrFuture], *, backend: Backend | None = None) -> FuturesProgram:
        return FuturesProgram(futures, select_backend(backend, self.default_backend))

    def price(
        self,
        futures: list[SofrFuture],
        market,
        *,
        backend: Backend | None = None,
    ) -> FuturesPricingResult:
        return self.compile(futures, backend=backend).price(market)


__all__ = ["FuturesPricer", "FuturesProgram", "FuturesPricingResult", "FuturesRiskResult"]
