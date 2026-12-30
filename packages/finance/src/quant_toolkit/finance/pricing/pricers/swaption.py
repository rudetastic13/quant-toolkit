"""European Black/Bachelier swaption pricer with analytic option and curve greeks."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, ClassVar, NamedTuple, Sequence

import numpy as np

from quant_toolkit.common.registry import register_with
from quant_toolkit.finance.instruments.priceable import compile_instruments, pricer_registry
from quant_toolkit.finance.products import Swaption
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.vols import ModelVolCube, VolUnits
from quant_toolkit.finance.pricing.kernels.inputs import KernelResult
from quant_toolkit.finance.pricing.engines import GradientResult, kernel, select_backend
from quant_toolkit.finance.pricing.engines.numpy.option import OptionGreeks
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.pricers.protocol import (
    CURVE_MEASURES,
    PillarGradient,
    declare_measures,
    on_demand,
    register_curve_measures,
    resolve_requests,
)
from quant_toolkit.finance.pricing.results import MeasureResult
from quant_toolkit.finance.pricing.types import KERNEL_BACHELIER, KERNEL_BLACK, Backend

_GREEKS = tuple(item.name for item in fields(OptionGreeks))

# The option model follows the cube: its quoting convention names the kernel in ``kernel_registry``.
OPTION_KERNEL = {
    VolUnits.Lognormal: KERNEL_BLACK,
    VolUnits.Normal: KERNEL_BACHELIER,
}


@dataclass(frozen=True)
class SwaptionPricingResult(MeasureResult):
    """Reprice output; ``greeks`` are monetary — every unit (per-annuity) greek scaled by ``annuity``
    and by the option's ``position`` (so a sold option has negative PV and vega)."""

    pv: np.ndarray
    forward: np.ndarray
    annuity: np.ndarray
    volatility: np.ndarray
    greeks: OptionGreeks
    extras: dict[str, Any] = field(default_factory=dict)  # on-demand measures, by request name

    gradient_backend: Backend | None = None
    gradient_method: str | None = None

    fields: ClassVar[dict[str, str]] = {
        "pv": "pv",
        "forward": "forward",
        "annuity": "annuity",
        "volatility": "volatility",
        "greeks": "greeks",
        "delta": "greeks.delta",
        "gamma": "greeks.gamma",
        "vega": "greeks.vega",
        "vanna": "greeks.vanna",
        "volga": "greeks.volga",
    }

    @property
    def value(self) -> np.ndarray:
        """PV per option: the number risk differentiates."""
        return self.pv


@dataclass(frozen=True)
class SwaptionRiskResult:
    """Curve and vol risk per option.

    ``vol_gradient[name]`` is ``d pv / d params`` of the cube bound under ``name``, shape
    ``(n_options, n_params)``; an option priced off another cube has a zero row.
    """

    curve_gradient: np.ndarray
    dv01: np.ndarray
    vol_gradient: dict[str, np.ndarray]
    gradient_backend: Backend | None = None
    gradient_method: str | None = None


class _OptionBatch(NamedTuple):
    """One market evaluation, with Greeks per unit of annuity."""

    forward: np.ndarray
    annuity: np.ndarray
    expiry: np.ndarray
    volatility: np.ndarray
    unit: OptionGreeks
    cubes: dict[str, ModelVolCube]


class SwaptionProgram:
    """Compiled underlying swaps, repriced without rebuilding option geometry."""

    measures = declare_measures(SwaptionPricingResult.fields)

    def __init__(self, swaptions: list[Swaption], backend: Backend, *, gradient_backend: Backend | None = None):
        if not swaptions:
            raise ValueError("SwaptionPricer requires at least one swaption")
        self.swaptions = tuple(swaptions)
        unit_swaps = [option.underlying.with_fixed_coupon(1.0) for option in swaptions]
        self.program: PricingProgram = compile_instruments(
            unit_swaps, backend=backend, gradient_backend=gradient_backend
        )
        # Each fixed-float swap compiles its receive leg first.
        payer = np.array([option.payer for option in swaptions])
        first = 2 * np.arange(len(swaptions))
        self.fixed_leg = first + payer
        self.float_leg = first + ~payer
        self.position = np.array([option.position for option in swaptions], dtype=np.float64)
        self._strike = np.array([option.strike for option in swaptions], dtype=np.float64)
        self._expiry = np.array([option.expiry.to_numpy() for option in swaptions], dtype="datetime64[D]")
        self._tenor = np.array(
            [
                (swap.fixed_leg.maturity.toordinal() - swap.fixed_leg.effective.toordinal()) / 365.0
                for swap in unit_swaps
            ]
        )
        # Membership is contractual. Resolve cubes and their quoting units against each market.
        groups: dict[str, list[int]] = {}
        for i, option in enumerate(swaptions):
            name = option.vol_name or str(option.underlying.rate_index)
            groups.setdefault(name, []).append(i)
        self._vol_rows = {name: np.asarray(rows, dtype=np.intp) for name, rows in groups.items()}
        self._exercise_rows: list[tuple[str, bool, np.ndarray]] = []
        for name, rows in self._vol_rows.items():
            for is_call in (False, True):
                selected = rows[payer[rows] == is_call]
                if selected.size:
                    self._exercise_rows.append((name, is_call, selected))

    def _evaluate(self, market: MarketContext, raw: KernelResult) -> _OptionBatch:
        """Price the unit options using current forwards, expiries and volatility quotes."""
        if market.vols is None:
            raise ValueError("swaption pricing requires MarketContext.vols")
        fixed_pv = raw.leg_pv[self.fixed_leg]
        forward = -raw.leg_pv[self.float_leg] / fixed_pv
        annuity = np.abs(fixed_pv)
        days = (self._expiry - np.datetime64(market.origin, "D")).astype(np.int64)
        expiry = np.maximum(days, 0) / 365.0
        vol = np.empty_like(expiry)
        cubes = {}
        for name, rows in self._vol_rows.items():
            cube = market.vols.resolve(name)
            cubes[name] = cube
            vol[rows] = cube.vol(expiry[rows], self._tenor[rows], self._strike[rows], forward[rows])

        arrays = {greek: np.empty_like(forward) for greek in _GREEKS}
        for name, is_call, rows in self._exercise_rows:
            greeks = kernel(
                (OPTION_KERNEL[cubes[name].units], self.program.backend),
                forward[rows],
                self._strike[rows],
                expiry[rows],
                vol[rows],
                is_call=is_call,
            )
            for greek, target in arrays.items():
                target[rows] = getattr(greeks, greek)
        return _OptionBatch(forward, annuity, expiry, vol, OptionGreeks(**arrays), cubes)

    @property
    def n_positions(self) -> int:
        return len(self.swaptions)

    def price(self, market, requests: Sequence[str] | None = None, **settings) -> SwaptionPricingResult:
        """PV, forward, annuity, vol and monetary greeks per option.

        ``requests`` is checked against the known vocabulary; the kernel returns value and
        greeks in one pass, so every field is always populated.  ``zero_ladder`` (curve delta at
        sticky strike as a :class:`PillarRisk`) uses the selected gradient engine only when
        named, as do ``dv01``, ``gamma_1bp`` and ``gamma_ladder``.  The curve gammas difference
        that sticky-strike delta, so they are gamma at fixed vol; ``gamma`` is a different thing,
        the option's gamma to the forward.
        """
        asked = resolve_requests(requests, self.measures, SwaptionPricingResult.fields)
        gradient = None if asked.isdisjoint(CURVE_MEASURES) else self.program.gradient(market)
        raw = self.program.pricing_kernel(market, gradient)
        batch = self._evaluate(market, raw)
        scale = self.position * batch.annuity
        monetary = OptionGreeks(**{name: scale * getattr(batch.unit, name) for name in _GREEKS})
        cache = self.program.measure_cache(asked, settings, gradient)
        if gradient is not None:
            cache["pillar_gradient"] = self._pillar(
                market, gradient, monetary.value, batch.unit if raw is gradient.primal else None
            )
        return SwaptionPricingResult(
            pv=monetary.value,
            forward=batch.forward,
            annuity=batch.annuity,
            volatility=batch.volatility,
            greeks=monetary,
            extras=on_demand(self, market, asked, cache, settings),
            gradient_backend=gradient.backend if gradient else None,
            gradient_method=gradient.method if gradient else None,
        )

    def _curve_gradient(self, adjoint: GradientResult, unit: OptionGreeks, curve: str | None = None) -> np.ndarray:
        """Chain sticky-strike option delta through the forward and annuity."""
        if curve is None:
            flow_gradient = adjoint.cashflow_index_gradient + adjoint.cashflow_funding_gradient
        else:
            flow_gradient = adjoint.cashflow_gradient(curve, role="total")
        leg_gradient = np.add.reduceat(flow_gradient, self.program.inputs.leg_offsets, axis=0)
        fixed_gradient = leg_gradient[self.fixed_leg]
        float_gradient = leg_gradient[self.float_leg]
        fixed_pv = adjoint.primal.leg_pv[self.fixed_leg]
        float_pv = adjoint.primal.leg_pv[self.float_leg]
        annuity = np.abs(fixed_pv)
        d_forward = (
            -(float_gradient * fixed_pv[:, None] - float_pv[:, None] * fixed_gradient) / (fixed_pv * fixed_pv)[:, None]
        )
        d_annuity = np.sign(fixed_pv)[:, None] * fixed_gradient

        return self.position[:, None] * (
            unit.value[:, None] * d_annuity + annuity[:, None] * unit.delta[:, None] * d_forward
        )

    def risk(self, market, curve: str | None = None, *, bp: float = 1e-4) -> SwaptionRiskResult:
        """Sticky-strike curve risk and monetary vega spread onto the cube parameters."""
        adjoint = self.program.gradient(market)
        batch = self._evaluate(market, adjoint.primal)
        curve_gradient = self._curve_gradient(adjoint, batch.unit, curve)
        vega = self.position * batch.annuity * batch.unit.vega
        vol_gradient = {}
        for name, rows in self._vol_rows.items():
            cube = batch.cubes[name]
            gradient = np.zeros((self.n_positions, cube.params.size))
            gradient[rows] = vega[rows, None] * cube.vol_gradient(
                batch.expiry[rows], self._tenor[rows], self._strike[rows], batch.forward[rows]
            )
            vol_gradient[name] = gradient
        return SwaptionRiskResult(
            curve_gradient=curve_gradient,
            dv01=curve_gradient * bp,
            vol_gradient=vol_gradient,
            gradient_backend=adjoint.backend,
            gradient_method=adjoint.method,
        )

    def _pillar(
        self, market, gradient: GradientResult, value: np.ndarray, unit: OptionGreeks | None = None
    ) -> PillarGradient:
        if unit is None:
            unit = self._evaluate(market, gradient.primal).unit
        return PillarGradient(
            gradient.layout, self._curve_gradient(gradient, unit), value, gradient.backend, gradient.method
        )

    def pillar_gradient(self, market, *, backend: Backend | None = None) -> PillarGradient:
        """Curve delta at sticky strike over every curve parameter."""
        gradient = self.program.gradient(market, backend=backend)
        raw = self.program.pricing_kernel(market, gradient)
        batch = self._evaluate(market, raw)
        value = self.position * batch.annuity * batch.unit.value
        return self._pillar(market, gradient, value, batch.unit if raw is gradient.primal else None)


register_curve_measures(SwaptionProgram, lambda product: product.program.inputs)


@register_with(pricer_registry, Swaption, overwrite=True)
class SwaptionPricer:
    default_backend = Backend.Numpy

    def compile(
        self, swaptions: list[Swaption], *, backend: Backend | None = None, gradient_backend: Backend | None = None
    ) -> SwaptionProgram:
        return SwaptionProgram(
            swaptions, select_backend(backend, self.default_backend), gradient_backend=gradient_backend
        )

    def price(self, swaptions: list[Swaption], market, *, backend: Backend | None = None):
        return self.compile(swaptions, backend=backend).price(market)
