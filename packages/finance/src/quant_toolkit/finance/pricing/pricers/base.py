"""PricingProgram — the compile-once / reprice-many primitive.

``PricingProgram`` wraps the columnar ``KernelInputs`` produced by the compiler: instruments
are *compiled* into a program once, then *run* (repriced) against any market.  A scenario or
curve shock is a single ``reprice(market)`` over the *same* compiled arrays — no instrument
rebuild.  This is the structural fix for the legacy approach that rebuilt the whole trade per
shocked curve.  The future Sensitivities layer bumps the market and calls ``reprice`` here.

It is intentionally NOT called "Portfolio" — it has no positions, P&L, or book identity;
that word is reserved for the book abstraction designed in docs/portfolio_and_scenarios.md,
which sits on top of this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar, Sequence

import numpy as np

from quant_toolkit.common.graph import Run
from quant_toolkit.finance.pricing.calculators import legs
from quant_toolkit.finance.pricing.engines import program_class
from quant_toolkit.finance.pricing.graphs import ADJOINT_LEG_GRAPH, LEG_GRAPH
from quant_toolkit.finance.pricing.kernels.inputs import KernelInputs, KernelResult
from quant_toolkit.finance.pricing.pricers.protocol import (
    MeasureContext,
    PillarGradient,
    declare_measures,
    dv01_from,
    gamma_1bp_from,
    gamma_ladder_from,
    measure,
    on_demand,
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


@dataclass
class PricingProgram:
    """Compiled form with lazily cached backend preparation; reprice without rebuilding."""

    inputs: KernelInputs
    backend: Backend = Backend.Numpy
    spread_legs: tuple[int, ...] = ()  # quoted leg indices, including zero-spread basis swaps
    _prepared: dict = field(default_factory=dict, init=False, repr=False, compare=False)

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

    def prepare(self, market, *, backend: Backend | None = None):
        """The engine program for ``backend``, prepared against ``market`` and cached per backend.

        Preparation is keyed to the market's curve geometry (origin, pillars, schemes): scenario and
        bump markets share it, and a market with a different geometry rebuilds it.  The engine is
        looked up in ``program_registry``, so a new backend needs no change here.
        """
        selected = self.backend if backend is None else Backend(backend)
        prepared = self._prepared.get(selected)
        if prepared is None or not prepared.compatible(market):
            prepared = program_class(selected)(self.inputs, market)
            self._prepared[selected] = prepared
        return prepared

    def reprice(self, market, *, backend: Backend | None = None):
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
            :class:`PillarRisk` each: total, projection-only, discounting-only) run the Numba
            adjoint and are computed only when named.  ``pv01``, ``annuity`` and ``par_coupon``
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
        # PV-only and calibration calls need just the two arrays already returned by the kernel.
        if not settings and asked <= _ALWAYS_PRICED:
            kernel = self.reprice(market, backend=backend)
            return PricingResult(legs.pv(kernel), legs.leg_pvs(kernel))

        selected = self.backend if backend is None else Backend(backend)
        fused = selected == Backend.Numba and not asked.isdisjoint(_ADJOINT_MEASURES)
        graph = ADJOINT_LEG_GRAPH if fused else LEG_GRAPH
        run = Run(graph, {"program": self, "market": market, "backend": backend})
        targets = _ALWAYS_PRICED | (asked & _GRAPH_MEASURES)
        values = run.get(*targets)
        instrument_pv = values.pop("pv")
        leg_pv = values.pop("leg_pvs")

        # Risk and basis spread requests share the graph's pass with the coupon measures.
        remaining = asked - _BASE_MEASURES
        if remaining or settings:
            cache = {"kernel": run["kernel"]}
            if fused:
                cache["adjoint"] = run["adjoint"]
            values.update(on_demand(self, market, remaining, cache, settings))

        # Preserve the existing extras order across graph and registry measures.
        if len(values) > 1:
            values = dict(sorted(values.items()))
        cashflows = self._cashflow_report(run["kernel"]) if "cashflows" in asked else None
        return PricingResult(instrument_pv=instrument_pv, leg_pv=leg_pv, cashflows=cashflows, extras=values)

    def _cashflow_report(self, kr: KernelResult) -> CashflowReport:
        """Keep edits to a report local to the pricing call."""
        ki = self.inputs
        if kr.df is None:
            # Compatibility fallback for an engine that has not supplied payment DFs.
            cash = ki.notional * kr.rate * ki.period_frac
            with np.errstate(divide="ignore", invalid="ignore"):
                df = np.where(cash * ki.sign != 0.0, kr.flow_pv / (cash * ki.sign), np.nan)
        else:
            df = kr.df
        # Kernel arrays belong to this call. Copy only the columns shared across markets.
        return CashflowReport(
            pay_dates=ki.pay_dates.copy(),
            leg=self._flow_legs.copy(),
            notional=ki.notional.copy(),
            rate=kr.rate,
            period_frac=ki.period_frac.copy(),
            df=df,
            sign=ki.sign.copy(),
            flow_pv=kr.flow_pv,
            is_principal=ki.is_principal.copy(),
        )

    def pillar_gradient(self, market) -> PillarGradient:
        """Total (projection + discounting) ``d PV / d z`` from the Numba adjoint."""
        numba = self.prepare(market, backend=Backend.Numba)
        result = numba.value_and_grad(market)
        return PillarGradient(numba.layout, result.instrument_total_gradient, result.primal.instrument_pv)


# Measures served by the Numba adjoint pass (which also produces PV).
_ADJOINT_MEASURES = frozenset({"zero_ladder", "index_ladder", "funding_ladder", "dv01", "gamma_1bp", "gamma_ladder"})


def _adjoint(program: PricingProgram, market, context: MeasureContext):
    """The Numba adjoint result, run once per ``price`` call."""
    cache = context.cache
    if "adjoint" not in cache:
        cache["adjoint"] = program.prepare(market, backend=Backend.Numba).value_and_grad(market)
    return cache["adjoint"]


def _gradient(program: PricingProgram, market, context: MeasureContext) -> PillarGradient:
    """The total pillar gradient from the shared adjoint pass, also published as the call's base gradient."""
    cache = context.cache
    if "pillar_gradient" not in cache:
        result = _adjoint(program, market, context)
        cache["pillar_gradient"] = PillarGradient(
            result.layout, result.instrument_total_gradient, result.primal.instrument_pv
        )
    return cache["pillar_gradient"]


def _ladder(program: PricingProgram, market, context: MeasureContext, attribute: str):
    from quant_toolkit.finance.pricing.risk.pillar import PillarRisk

    result = _adjoint(program, market, context)
    pillar = PillarRisk.from_layout(result.layout, getattr(result, attribute), result.primal.instrument_pv)
    return context.ladder(market, pillar)


@measure(PricingProgram, "dv01")
def _dv01(program, market, context):
    """PV change for +1bp on every zero pillar of one curve; see :func:`dv01_from`."""
    return dv01_from(_gradient(program, market, context), program.inputs, market, context)


@measure(PricingProgram, "zero_ladder")
def _zero_ladder(program, market, context):
    """Total ``d PV / d z`` per instrument (projection + discounting)."""
    return _ladder(program, market, context, "instrument_total_gradient")


@measure(PricingProgram, "index_ladder")
def _index_ladder(program, market, context):
    """``d PV / d z`` through projection only."""
    return _ladder(program, market, context, "instrument_index_gradient")


@measure(PricingProgram, "funding_ladder")
def _funding_ladder(program, market, context):
    """``d PV / d z`` through discounting only."""
    return _ladder(program, market, context, "instrument_funding_gradient")


@measure(PricingProgram, "gamma_1bp")
def _gamma_1bp(program, market, context):
    """Change in ``dv01`` for a +1bp parallel move of the same curve; see :func:`gamma_1bp_from`."""
    _gradient(program, market, context)
    return gamma_1bp_from(program, program.inputs, market, context)


@measure(PricingProgram, "gamma_ladder")
def _gamma_ladder(program, market, context):
    """Per-pillar change in 01 for that move; see :func:`gamma_ladder_from`."""
    _gradient(program, market, context)
    return gamma_ladder_from(program, program.inputs, market, context)


@measure(PricingProgram, "par_spread")
def _par_spread(program: PricingProgram, market, context: MeasureContext) -> np.ndarray:
    """Solve PV + (par - spread) * signed annuity = 0 on each quoted basis leg.

    Other instruments and legs with no remaining spread exposure return NaN.
    """
    ki = program.inputs
    out = np.full(ki.n_instruments, np.nan)
    if not program.spread_legs:
        return out
    kr = context.cache["kernel"]
    if kr.df is None:
        raise NotImplementedError("par_spread needs payment discount factors from the engine")
    legs = np.asarray(program.spread_legs)
    rows = ki.leg_instrument[legs]
    weights = ki.sign * ki.notional * ki.period_frac * kr.df
    weights[ki.is_principal] = 0.0
    annuity = np.add.reduceat(weights, ki.leg_offsets)[legs]
    live = annuity != 0.0
    spread = ki.spread[ki.leg_offsets[legs]]
    out[rows[live]] = spread[live] - kr.instrument_pv[rows[live]] / annuity[live]
    return out


__all__ = ["PricingProgram"]
