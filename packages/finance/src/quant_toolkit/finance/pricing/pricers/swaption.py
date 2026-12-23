"""European Black/Bachelier swaption pricer with analytic option and curve greeks."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, ClassVar, Sequence

import numpy as np

from quant_toolkit.common.registry import register_with
from quant_toolkit.finance.instruments.priceable import compile_instruments, pricer_registry
from quant_toolkit.finance.products import Swaption
from quant_toolkit.finance.markets.vols import VolUnits
from quant_toolkit.finance.pricing.engines import GradientResult, kernel, select_backend
from quant_toolkit.finance.pricing.engines.numpy.option import OptionGreeks
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.pricers.protocol import (
    CURVE_MEASURES,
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
from quant_toolkit.finance.pricing.types import KERNEL_BACHELIER, KERNEL_BLACK, Backend

# The option model follows the cube: its quoting convention names the kernel in ``kernel_registry``.
OPTION_KERNEL = {
    VolUnits.Lognormal: KERNEL_BLACK,
    VolUnits.Normal: KERNEL_BACHELIER,
}


@dataclass(frozen=True)
class SwaptionPricingResult:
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
        "pv": "pv", "forward": "forward", "annuity": "annuity", "volatility": "volatility", "greeks": "greeks",
        "delta": "greeks.delta", "gamma": "greeks.gamma", "vega": "greeks.vega",
        "vanna": "greeks.vanna", "volga": "greeks.volga",
    }

    def get(self, measure: str):
        """Measure by request name; ``None`` if a swaption does not answer it."""
        return read_measure(self, self.fields, measure)

    def as_dict(self, measures=None) -> dict[str, Any]:
        """``{request name: value}``; see :func:`measures_dict`."""
        return measures_dict(self, self.fields, measures)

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
        self._payer = np.array([option.payer for option in swaptions])
        first = 2 * np.arange(len(swaptions))
        self.fixed_leg = first + self._payer
        self.float_leg = first + ~self._payer
        self.position = np.array([option.position for option in swaptions], dtype=np.float64)
        self._strike = np.array([option.strike for option in swaptions], dtype=np.float64)
        self._expiry = np.array([option.expiry.to_numpy() for option in swaptions], dtype="datetime64[D]")
        self._tenor = np.array(
            [
                (swap.fixed_leg.maturity.toordinal() - swap.fixed_leg.effective.toordinal()) / 365.0
                for swap in unit_swaps
            ]
        )
        names = np.array([option.vol_name or str(option.underlying.rate_index) for option in swaptions])
        self._vol_groups = {name: names == name for name in dict.fromkeys(names.tolist())}

    def _underlying(self, raw):
        fixed_pv = raw.leg_pv[self.fixed_leg]
        float_pv = raw.leg_pv[self.float_leg]
        forward = -float_pv / fixed_pv
        annuity = np.abs(fixed_pv)
        return forward, annuity

    def _option_inputs(self, market, forward):
        """Strike, expiry, tenor and vol per option, plus the ``(name, cube, mask)`` groups the vols came from."""
        if market.vols is None:
            raise ValueError("swaption pricing requires MarketContext.vols")
        days = (self._expiry - np.datetime64(market.origin, "D")).astype(np.int64)
        expiry = np.maximum(days, 0) / 365.0
        vol = np.empty_like(expiry)
        groups = []
        for name, mask in self._vol_groups.items():
            cube = market.vols.resolve(name)
            vol[mask] = cube.vol(expiry[mask], self._tenor[mask], self._strike[mask], forward[mask])
            groups.append((name, cube, mask))
        return self._strike, expiry, self._tenor, vol, groups

    def _unit_greeks(self, forward, strike, expiry, vol, groups) -> OptionGreeks:
        """Per-annuity value and greeks, each cube's options through the kernel its units name."""
        backend = self.program.backend
        arrays = [np.empty_like(forward) for _ in range(6)]
        for _name, cube, mask in groups:
            kernel_id = OPTION_KERNEL[cube.units]
            for is_call in (False, True):
                selected = mask & (self._payer == is_call)
                if not selected.any():
                    continue
                greeks = kernel(
                    (kernel_id, backend),
                    forward[selected], strike[selected], expiry[selected], vol[selected], is_call=is_call
                )
                for target, source in zip(arrays, dataclasses.astuple(greeks)):
                    target[selected] = source
        return OptionGreeks(*arrays)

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
        forward, annuity = self._underlying(raw)
        strike, expiry, _, vol, groups = self._option_inputs(market, forward)
        unit = self._unit_greeks(forward, strike, expiry, vol, groups)
        monetary = OptionGreeks(*(self.position * annuity * value for value in dataclasses.astuple(unit)))
        cache = {}
        if gradient is not None:
            pillar = self._pillar(market, gradient, monetary.value, unit if raw is gradient.primal else None)
            cache = {"pillar_gradient": pillar, "gradient_backend": gradient.backend}
        return SwaptionPricingResult(
            pv=monetary.value,
            forward=forward,
            annuity=annuity,
            volatility=vol,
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
        d_forward = -(
            float_gradient * fixed_pv[:, None] - float_pv[:, None] * fixed_gradient
        ) / (fixed_pv * fixed_pv)[:, None]
        d_annuity = np.sign(fixed_pv)[:, None] * fixed_gradient

        return self.position[:, None] * (
            unit.value[:, None] * d_annuity + annuity[:, None] * unit.delta[:, None] * d_forward
        )

    def risk(self, market, curve: str | None = None, *, bp: float = 1e-4) -> SwaptionRiskResult:
        """Sticky-strike curve risk and monetary vega spread onto the cube parameters."""
        adjoint = self.program.gradient(market)
        forward, annuity = self._underlying(adjoint.primal)
        strike, expiry, tenor, vol, groups = self._option_inputs(market, forward)
        unit = self._unit_greeks(forward, strike, expiry, vol, groups)
        curve_gradient = self._curve_gradient(adjoint, unit, curve)
        vega = self.position * annuity * unit.vega
        vol_gradient = {}
        for name, cube, mask in groups:
            gradient = np.zeros((len(self.swaptions), cube.params.size))
            gradient[mask] = vega[mask, None] * cube.vol_gradient(expiry[mask], tenor[mask], strike[mask], forward[mask])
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
            forward, _ = self._underlying(gradient.primal)
            strike, expiry, _, vol, groups = self._option_inputs(market, forward)
            unit = self._unit_greeks(forward, strike, expiry, vol, groups)
        return PillarGradient(
            gradient.layout, self._curve_gradient(gradient, unit), value, gradient.backend, gradient.method
        )

    def pillar_gradient(self, market, *, backend: Backend | None = None) -> PillarGradient:
        """Curve delta at sticky strike over every curve parameter."""
        gradient = self.program.gradient(market, backend=backend)
        raw = self.program.pricing_kernel(market, gradient)
        forward, annuity = self._underlying(raw)
        strike, expiry, _, vol, groups = self._option_inputs(market, forward)
        unit = self._unit_greeks(forward, strike, expiry, vol, groups)
        value = self.position * annuity * unit.value
        return self._pillar(market, gradient, value, unit if raw is gradient.primal else None)


measure(SwaptionProgram, "zero_ladder")(pillar_measure)


@measure(SwaptionProgram, "dv01")
def _dv01(program, market, context):
    """Change in PV at sticky strike for +1bp on every zero pillar of one curve; see :func:`dv01_from`."""
    return dv01_from(context.gradient(program, market), program.program.inputs, market, context)


@measure(SwaptionProgram, "gamma_1bp")
def _gamma_1bp(program, market, context):
    """Change in ``dv01`` for a +1bp parallel move of the same curve; see :func:`gamma_1bp_from`."""
    return gamma_1bp_from(program, program.program.inputs, market, context)


@measure(SwaptionProgram, "gamma_ladder")
def _gamma_ladder(program, market, context):
    """Per-pillar change in 01 for that move; see :func:`gamma_ladder_from`."""
    return gamma_ladder_from(program, program.program.inputs, market, context)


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


__all__ = ["SwaptionPricer", "SwaptionProgram", "SwaptionPricingResult", "SwaptionRiskResult"]
