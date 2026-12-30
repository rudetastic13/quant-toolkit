"""Compile-once pricing for a batch of legs across market scenarios.

The program retains contract geometry and compatible prepared engines. Each
valuation owns its graph run, market-dependent values and requested results.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, Sequence

import numpy as np

from quant_toolkit.common.graph import Run
from quant_toolkit.finance.pricing.calculators import legs
from quant_toolkit.finance.pricing.engines import GradientMethod, GradientResult, PricingEngine
from quant_toolkit.finance.pricing.engines.finite_difference import finite_difference
from quant_toolkit.finance.pricing.engines.selection import PreparedEngine, select_gradient_engine
from quant_toolkit.finance.pricing.graphs import ADJOINT_LEG_GRAPH, LEG_GRAPH
from quant_toolkit.finance.pricing.kernels.inputs import KernelInputs, KernelResult
from quant_toolkit.finance.pricing.pricers.curve_measures import curve_rows
from quant_toolkit.finance.pricing.pricers.protocol import (
    CURVE_MEASURES,
    MeasureContext,
    PillarGradient,
    declare_measures,
    measure,
    on_demand,
    register_curve_measures,
    resolve_requests,
)
from quant_toolkit.finance.pricing.results import CashflowReport, PricingResult
from quant_toolkit.finance.pricing.types import Backend
from quant_toolkit.finance.pricing.valuation import Valuation

if TYPE_CHECKING:
    from quant_toolkit.finance.markets.context import MarketContext

_GRAPH_MEASURES = frozenset(LEG_GRAPH.measures)
_BASE_MEASURES = _GRAPH_MEASURES.union(PricingResult.fields)
_ALWAYS_PRICED = frozenset({"pv", "leg_pvs"})
_KERNEL_MEASURES = frozenset(PricingResult.fields)
_ADJOINT_MEASURES = CURVE_MEASURES | {"index_ladder", "funding_ladder"}
_PARALLEL_MEASURES = CURVE_MEASURES - {"zero_ladder"}


@dataclass
class PricingProgram:
    """Compiled form with lazily cached backend preparation; reprice without rebuilding."""

    inputs: KernelInputs
    backend: Backend = Backend.Numpy
    spread_legs: tuple[int, ...] = ()  # quoted leg indices, including zero-spread basis swaps
    gradient_backend: Backend | None = field(default=None, kw_only=True)
    _warned_fallback: bool = field(default=False, init=False, repr=False, compare=False)
    _prepared: dict[Backend, PreparedEngine] = field(default_factory=dict, init=False, repr=False, compare=False)

    measures: ClassVar[frozenset[str]] = declare_measures(_BASE_MEASURES)

    @property
    def n_positions(self) -> int:
        return int(self.inputs.n_instruments)

    @cached_property
    def _flow_legs(self) -> np.ndarray:
        """Owning leg per flow for coupon aggregation and cashflow reports."""
        ki = self.inputs
        return np.repeat(np.arange(ki.n_legs), np.diff(np.append(ki.leg_offsets, ki.n_flows)))

    @cached_property
    def coupon_geometry(self) -> legs.CouponGeometry:
        """Fixed coupon rows shared across markets, prepared on first use."""
        return legs.coupon_geometry(self.inputs, self._flow_legs)

    @cached_property
    def _curve_rows(self) -> dict[str, np.ndarray]:
        """Default reporting groups depend only on the compiled legs."""
        return curve_rows(self.inputs)

    def measure_cache(self, asked: frozenset[str], settings: dict, gradient: GradientResult | None) -> dict:
        """Seed a fresh risk request with the backend and any reusable position groups."""
        if gradient is None:
            return {}
        cache: dict = {"gradient_backend": gradient.backend}
        if settings.get("curve") is None and not asked.isdisjoint(_PARALLEL_MEASURES):
            cache["curve_rows"] = self._curve_rows
        return cache

    def _prepare(self, market: MarketContext, backend: Backend) -> PreparedEngine:
        """Reuse the engine and its native capability until the market geometry changes."""
        prepared = self._prepared.get(backend)
        if prepared is None or not prepared.engine.compatible(market):
            prepared = PreparedEngine.build(self.inputs, market, backend)
            self._prepared[backend] = prepared
        return prepared

    def prepare(self, market: MarketContext, *, backend: Backend | None = None) -> PricingEngine:
        """Return the selected pricing engine prepared for this market's curve geometry."""
        selected = self.backend if backend is None else Backend(backend)
        return self._prepare(market, selected).engine

    def native_backend(self, market: MarketContext) -> Backend | None:
        """Return the selected native gradient backend, or None for numerical risk."""
        selected = select_gradient_engine(self._prepare, market, self.backend, self.gradient_backend)
        return selected.backend if selected.native is not None else None

    def gradient(
        self,
        market: MarketContext,
        *,
        method: GradientMethod = "auto",
        backend: Backend | None = None,
        step: float = 1e-5,
        pricing_backend: Backend | None = None,
    ) -> GradientResult:
        """Return cashflow and instrument gradients per unit of owned curve parameter.

        An explicit backend overrides the compiled gradient backend. Otherwise
        prefer the effective pricing engine, then Numba, then central differences.
        The finite difference step is in absolute parameter units.
        """
        pricing = self.backend if pricing_backend is None else Backend(pricing_backend)
        pin = self.gradient_backend if backend is None else backend
        selected = select_gradient_engine(self._prepare, market, pricing, pin, method)
        if method != "finite_difference" and selected.native is not None:
            result = selected.native.value_and_grad(market)
            return result if result.backend == selected.backend else replace(result, backend=selected.backend)
        if method == "auto" and not self._warned_fallback:
            warnings.warn(
                f"{selected.backend.name} gradient using finite differences (two reprices per curve parameter)",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_fallback = True
        return finite_difference(self.inputs, market, selected.engine, selected.backend, step=step)

    def pricing_kernel(
        self, market: MarketContext, gradient: GradientResult | None, backend: Backend | None = None
    ) -> KernelResult:
        """Reuse the primal only when the requested pricing engine produced it."""
        selected = self.backend if backend is None else Backend(backend)
        if gradient is not None and gradient.backend == selected:
            return gradient.primal
        return self.reprice(market, backend=backend)

    def reprice(self, market: MarketContext, *, backend: Backend | None = None) -> KernelResult:
        """Raw kernel result (instrument/leg/flow PVs + realized rates)."""
        return self.prepare(market, backend=backend).reprice(market)

    def valuation(self, market: MarketContext) -> Valuation:
        """Reuse one pricing run across successive requests for this batch."""
        run = Run(LEG_GRAPH, {"program": self, "market": market, "backend": None})
        return Valuation(run, _GRAPH_MEASURES)

    def price(
        self,
        market,
        requests: Sequence[str] | None = None,
        *,
        backend: Backend | None = None,
        **settings,
    ) -> PricingResult:
        """PV per instrument and per leg, with the cashflow table when asked for.

        Parameters
        ----------
        market : MarketContext
        requests : sequence of str, optional
            ``None`` is ``pv`` + ``leg_pvs`` + ``cashflows``.  ``pv`` and ``leg_pvs`` come from the
            one kernel pass and are always populated; ``cashflows`` is assembled only when
            requested.  ``zero_ladder``, ``index_ladder`` and ``funding_ladder`` (a
            :class:`PillarRisk` each: total, projection-only, discounting-only) use the selected
            gradient engine and are computed only when named.  ``pv01``, ``annuity`` and ``par_coupon``
            (one number per instrument, from its fixed coupon flows) are also on request, as
            is ``par_spread`` (annual decimal basis spread).
            ``dv01`` reports the PV change for +1bp on every zero pillar of one curve, with
            ``gamma_1bp`` (the change in that ``dv01`` for a +1bp parallel move) and
            ``gamma_ladder`` (the same per pillar, a :class:`PillarRisk`).  A measure only another product answers
            (``"vega"``) is skipped and reads ``None`` from ``result.get``.
        backend : Backend, optional
        **settings
            ``curve`` : the curve ``dv01`` reports against.  Default: each instrument's own
            projection curve (its discount curve if it projects off nothing; ``nan`` if its
            legs project off several).
            ``gamma_step`` : the bump behind ``gamma_1bp`` / ``gamma_ladder``, zero-rate units
            (default ``1e-5``).
            ``rebind_template`` : with a template, rebind it at each bumped market behind the
            gammas (default ``False``: the template stays as bound).
            ``template`` : a ``RiskTemplate`` (bound or not).  The ladders come back as
            ``QuoteRisk`` and ``dv01`` as +1bp on the template's quotes on the curve.

        Raises
        ------
        ValueError
            If a request is a name no program answers.
        TypeError
            If a setting is not recognised.
        """
        asked = resolve_requests(requests, self.measures, PricingResult.fields)
        if not settings and asked <= _KERNEL_MEASURES:
            kernel = self.reprice(market, backend=backend)
            return PricingResult(legs.pv(kernel), legs.leg_pvs(kernel), self._report(asked, kernel))

        needs_gradient = not asked.isdisjoint(_ADJOINT_MEASURES)
        graph = ADJOINT_LEG_GRAPH if needs_gradient else LEG_GRAPH
        run = Run(graph, {"program": self, "market": market, "backend": backend})
        targets = _ALWAYS_PRICED | (asked & _GRAPH_MEASURES)
        values = run.get(*targets)
        instrument_pv = values.pop("pv")
        leg_pv = values.pop("leg_pvs")
        kernel = run["kernel"]
        gradient = run["adjoint"] if needs_gradient else None
        remaining = asked - _BASE_MEASURES
        if remaining or settings:
            cache = self.measure_cache(remaining, settings, gradient)
            cache["kernel"] = kernel
            if gradient is not None:
                cache["adjoint"] = gradient
                if not remaining.isdisjoint(CURVE_MEASURES):
                    cache["pillar_gradient"] = _pillar(gradient)
            values.update(on_demand(self, market, remaining, cache, settings))

        return PricingResult(
            instrument_pv=instrument_pv,
            leg_pv=leg_pv,
            cashflows=self._report(asked, kernel),
            extras=dict(sorted(values.items())) if len(values) > 1 else values,
            gradient_backend=gradient.backend if gradient else None,
            gradient_method=gradient.method if gradient else None,
        )

    def _report(self, asked: frozenset[str], kernel: KernelResult) -> CashflowReport | None:
        """Build flow ownership and the report only when requested."""
        if "cashflows" in asked:
            return CashflowReport.from_kernel(self.inputs, kernel, self._flow_legs)
        return None

    def pillar_gradient(self, market: MarketContext, *, backend: Backend | None = None) -> PillarGradient:
        """Total projection and funding risk from the selected gradient engine."""
        return _pillar(self.gradient(market, backend=backend))


def _pillar(result: GradientResult) -> PillarGradient:
    return PillarGradient(
        result.layout, result.instrument_total_gradient, result.primal.instrument_pv, result.backend, result.method
    )


register_curve_measures(PricingProgram, lambda program: program.inputs)


def _leg_ladder(program: PricingProgram, market: MarketContext, context: MeasureContext, *, funding: bool):
    """Label role-specific gradients using the requested pricing engine's PV."""
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

    if "adjoint" not in context.cache:
        context.cache["adjoint"] = program.gradient(market)
    gradient = context.cache["adjoint"]
    values = gradient.instrument_funding_gradient if funding else gradient.instrument_index_gradient
    kernel = context.cache.get("kernel", gradient.primal)
    return context.ladder(market, PillarRisk.from_layout(gradient.layout, values, kernel.instrument_pv))


@measure(PricingProgram, "index_ladder")
def _index_ladder(program: PricingProgram, market: MarketContext, context: MeasureContext):
    """Curve sensitivity through projection only."""
    return _leg_ladder(program, market, context, funding=False)


@measure(PricingProgram, "funding_ladder")
def _funding_ladder(program: PricingProgram, market: MarketContext, context: MeasureContext):
    """Curve sensitivity through discounting only."""
    return _leg_ladder(program, market, context, funding=True)


@measure(PricingProgram, "par_spread")
def _par_spread(program: PricingProgram, market: MarketContext, context: MeasureContext) -> np.ndarray:
    """Annual decimal spread that gives zero PV on the quoted basis leg."""
    return legs.par_spread(program.inputs, program.spread_legs, context.cache["kernel"])
