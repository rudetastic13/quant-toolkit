"""Infer a calibration graph from quote targets and their actual market reads."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from typing import cast

import numpy as np

from quant_toolkit.common.dag import Dag
from quant_toolkit.common.graph import Graph, Run, View
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import ZeroCurve
from quant_toolkit.finance.pricing.calibration.calibrator import (
    CalibrationResult,
    CurveCalibrator,
    CurveDefinition,
    calibration_dependencies,
    calibration_pillars,
)
from quant_toolkit.finance.pricing.calibration.diagnostics import CalibrationDiagnostics
from quant_toolkit.finance.pricing.calibration.instruments import CalibrationInstrument
from quant_toolkit.finance.pricing.calibration.joint import JointCalibrationResult, JointCalibrator
from quant_toolkit.finance.pricing.calibration.solvers import GlobalSolver, Solver

Group = tuple[str, ...]
Node = Group | str
Fit = CalibrationResult | JointCalibrationResult


@dataclass(frozen=True)
class CalibrationGraphResult:
    """Final frozen market and fits by target. Members of a joint solve share one result."""

    market: MarketContext
    results: dict[str, Fit]

    @property
    def diagnostics(self) -> dict[str, CalibrationDiagnostics | None]:
        """Diagnostics by target, measured over its entire solve group."""
        return {key: fit.diagnostics for key, fit in self.results.items()}


def _assemble(base: MarketContext, atoms: Mapping[str, ZeroCurve], fits: Iterable[Fit]) -> MarketContext:
    """Merge only the fitted blocks, preserving aliases and shared composite identities."""
    updates = []
    for fit in fits:
        if isinstance(fit, CalibrationResult):
            updates.append((atoms[fit.target], fit.solver_result.x))
        else:
            updates.extend((atoms[key], fit.solver_result.x[block]) for key, block in fit.slices.items())
    return base.with_atom_params(updates)


@dataclass(frozen=True)
class CalibrationProgram:
    """Validated solve order and graph for a snapshot of helpers and a base market.

    Groups follow execution order. Dependencies name parameter owners, including
    external curves held fixed. Aliases map funding keys to their providers.
    """

    groups: tuple[Group, ...]
    dependencies: dict[str, tuple[str, ...]]
    aliases: dict[str, str]
    _graph: Graph[Node] = field(repr=False)
    _base: MarketContext = field(repr=False)
    _atoms: dict[str, ZeroCurve] = field(repr=False)

    def explain(self) -> str:
        """Show aliases, fixed inputs and solve groups without running a solver."""
        lines = [f"Alias {alias} -> {key}" for alias, key in sorted(self.aliases.items())]
        external = {dep for deps in self.dependencies.values() for dep in deps if dep not in self.dependencies}
        if external:
            lines.append(f"External {', '.join(sorted(external))}")
        for group in self.groups:
            needs = sorted({dep for key in group for dep in self.dependencies[key]} - set(group))
            action = "Joint" if len(group) > 1 else "Single"
            suffix = f" <- {', '.join(needs)}" if needs else ""
            lines.append(f"{action} {', '.join(group)}{suffix}")
        return "\n".join(lines)

    def calibrate(self, *, jacobian: bool = False) -> CalibrationGraphResult:
        """Execute each group once in a fresh run. Jacobians are local to each solve."""
        run = Run(self._graph, {"market": self._base, "jacobian": jacobian})
        fits = cast(dict[Group, Fit], run.get(*self.groups))
        if len(fits) == 1:
            fit = fits[self.groups[0]]
            return CalibrationGraphResult(fit.market, dict.fromkeys(self.groups[0], fit))

        market = _assemble(self._base, self._atoms, fits.values())
        results = {}
        for group, fit in fits.items():
            # Do not expose the initial guesses for unrelated branches in a group's market.
            if isinstance(fit, CalibrationResult):
                fit = replace(fit, market=market, zero_curve=market.owned(fit.target)[0])
            else:
                fit = replace(fit, market=market)
            results.update(dict.fromkeys(group, fit))
        return CalibrationGraphResult(market, results)


def _groups(dependencies: dict[str, tuple[str, ...]]) -> dict[str, Group]:
    """Collapse each set of mutually reachable targets before topological sorting."""
    reads = Dag[str]()
    for key, needs in dependencies.items():
        reads.add(key, *(name for name in needs if name in dependencies))
    groups: dict[str, Group] = {}
    for key in reads:
        if key not in groups:
            component = tuple(sorted(reads.closure(key) & reads.dependents(key)))
            groups.update(dict.fromkeys(component, component))
    return groups


def _register(
    graph: Graph[Node],
    group: Group,
    needs: tuple[Group, ...],
    calibrator: CurveCalibrator | JointCalibrator,
    atoms: Mapping[str, ZeroCurve],
) -> None:
    """Register a solver as one graph node, including all its numerical iterations."""

    @graph.node(group, "market", "jacobian", *needs)
    def solve(view: View[Node]) -> Fit:
        market = view["market"]
        if len(needs) == 1:
            market = view[needs[0]].market
        elif needs:
            market = _assemble(market, atoms, (view[dep] for dep in needs))
        return calibrator.calibrate(market, jacobian=view["jacobian"])


def _aliases(
    base: MarketContext,
    definitions: Mapping[str, CurveDefinition],
    strips: Mapping[str, list[CalibrationInstrument]],
) -> tuple[MarketContext, dict[str, str]]:
    """Apply explicit funding names before filling the standard USD discount read."""
    funding = {k for strip in strips.values() for h in strip for k in getattr(h, "discount_keys", ())}
    for key, definition in definitions.items():
        for alias in definition.discount_keys:
            parsed = CurveKey.parse(alias)
            if (
                not parsed.is_discount
                or parsed.currency != CurveKey.parse(key).currency
                or alias in strips
                or alias == key
            ):
                raise ValueError(f"invalid discount alias '{alias}' for '{key}'")
            if alias in base and base[alias].zero_curve is not base[key].zero_curve:
                raise ValueError(f"conflicting discount alias '{alias}' for '{key}'")
            if alias not in base:
                base = base.with_curve(alias, base[key].zero_curve)
            funding.add(alias)

    if "USD.STDCSA" in funding and "USD.STDCSA" not in base and "USD.SOFR.1D" in base:
        base = base.with_curve("USD.STDCSA", base["USD.SOFR.1D"].zero_curve)
    aliases = {}
    for name in sorted(funding):
        if name in base and (owner := base.curve_owner(name)) != name:
            aliases[name] = owner
    return base, aliases


def compile_calibration(
    instruments: Iterable[CalibrationInstrument],
    *,
    as_of: Date | None = None,
    market: MarketContext | None = None,
    targets: Sequence[CurveDefinition] = (),
    solver: Solver | None = None,
    warn_condition: float = 1e4,
) -> CalibrationProgram:
    """Plan a calibration without solving. Supply an as-of date or a starting market.

    Helpers declare targets and curve reads. Optional definitions override the
    interpolation for new curves and register funding aliases. Pre-register a
    composite to fit its owned spread. Registered curves without quotes stay fixed.
    The default GlobalSolver handles single curves and coupled groups alike.
    """
    if market is None:
        if as_of is None:
            raise ValueError("provide as_of or market")
        market = MarketContext(as_of)
    elif as_of is not None and market.as_of != as_of:
        raise ValueError("as_of differs from the market date")
    solver = GlobalSolver() if solver is None else solver
    strips: dict[str, list[CalibrationInstrument]] = defaultdict(list)
    for helper in instruments:
        strips[helper.curve].append(copy(helper))
    if not strips:
        raise ValueError("calibration requires at least one instrument")
    definitions = {target.key: target for target in targets}
    if len(definitions) != len(targets):
        raise ValueError("duplicate curve definition")
    for key in definitions:
        if key not in strips and key not in market:
            raise ValueError(f"no instruments for target '{key}'")

    # Seed all targets before resolving reads. The same market geometry is
    # shared by every solve, including independent branches.
    base = market
    atoms: dict[str, ZeroCurve] = {}
    for key in sorted(strips):
        if key not in definitions:
            definitions[key] = CurveDefinition(key)
        definition = definitions[key]
        strip = strips[key]
        strip.sort(key=lambda h: h.pillar_date)
        dates = calibration_pillars(strip, market.origin)
        quotes = np.array([h.quote.value for h in strip], dtype=np.float64)
        if not np.isfinite(quotes).all():
            raise ValueError(f"non-finite calibration quote for '{key}'")
        atoms[key] = definition.starting_curve(market, dates, quotes)
        if key not in base:
            base = base.with_curve(key, atoms[key])
    base, aliases = _aliases(base, definitions, strips)
    if not base.frozen:
        base = base.with_atom_params(())

    helpers = [h for key in sorted(strips) for h in strips[key]]
    reads = calibration_dependencies(base, helpers)
    dependencies = {key: tuple(sorted(names)) for key, names in reads.items()}
    groups = _groups(dependencies)
    graph = Graph[Node]()
    graph.input("market")
    graph.input("jacobian")
    for group in sorted(set(groups.values())):
        needs = {groups[name] for key in group for name in dependencies[key] if name in groups}
        needs.discard(group)
        group_helpers = [h for key in group for h in strips[key]]
        calibrator: CurveCalibrator | JointCalibrator
        if len(group) == 1:
            key = group[0]
            calibrator = CurveCalibrator(group_helpers, solver, definitions[key], warn_condition)
        else:
            if solver.requires_local_interpolation:
                raise ValueError(f"mutually dependent targets require a simultaneous solver: {', '.join(group)}")
            calibrator = JointCalibrator(group_helpers, [definitions[key] for key in group], solver, warn_condition)
        _register(graph, group, tuple(sorted(needs)), calibrator, atoms)
    graph.freeze()
    order = cast(tuple[Group, ...], graph.plan(*groups.values()).steps)
    return CalibrationProgram(order, dependencies, aliases, graph, base, atoms)


def calibrate(
    instruments: Iterable[CalibrationInstrument],
    *,
    as_of: Date | None = None,
    market: MarketContext | None = None,
    targets: Sequence[CurveDefinition] = (),
    solver: Solver | None = None,
    jacobian: bool = False,
    warn_condition: float = 1e4,
) -> CalibrationGraphResult:
    """Infer, order and solve a strip of calibration helpers in one call."""
    program = compile_calibration(
        instruments, as_of=as_of, market=market, targets=targets, solver=solver, warn_condition=warn_condition
    )
    return program.calibrate(jacobian=jacobian)
