"""Infer a calibration graph from quote targets and their actual market reads."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quant_toolkit.common.dag import Dag
from quant_toolkit.common.graph import Graph, Run, View
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import YieldCurve, ZeroCurve
from quant_toolkit.finance.pricing.calibration.batch import QuoteBatch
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
# Solve groups, plus the inputs "market", "jacobian", ("quotes", target) and ("start", group).
Node = Hashable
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
    """Validated solve order and compiled quote strips for a set of helpers and a base market.

    Groups follow execution order. Dependencies name parameter owners, including
    external curves held fixed. Aliases map funding keys to their providers.
    Quotes and pillar dates are read-only vectors by target, in ascending pillar
    order whatever the order of the helpers. Quotes hold the values supplied at
    compilation. Helpers, dates, fixings and external curves need a new program.
    """

    groups: tuple[Group, ...]
    dependencies: dict[str, tuple[str, ...]]
    aliases: dict[str, str]
    quotes: Mapping[str, NDArray[np.float64]]
    pillar_dates: Mapping[str, NDArray[np.datetime64]]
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

    def bind(
        self, quotes: Mapping[str | CurveKey, ArrayLike] | None = None, *, jacobian: bool = False
    ) -> CalibrationRun:
        """Start an independent run without solving.

        Parameters
        ----------
        quotes : mapping, optional
            Replacement quote vectors by target, laid out like ``quotes``. Other
            targets keep their compiled values. Use decimal rates and spreads,
            and ``(100 - price) / 100`` for futures.
        jacobian : bool
            Capture each solve's quote Jacobian, here and in every fork.
        """
        inputs: dict[Node, object] = {"market": self._base, "jacobian": jacobian}
        inputs.update((("start", group), None) for group in self.groups)
        inputs.update((("quotes", key), values) for key, values in self.quotes.items())
        inputs.update(self._quote_inputs({} if quotes is None else quotes))
        return CalibrationRun(self, Run(self._graph, inputs))

    def calibrate(self, *, jacobian: bool = False) -> CalibrationGraphResult:
        """Execute each group once in a fresh run. Jacobians are local to each solve."""
        return self.bind(jacobian=jacobian).result

    def _quote_inputs(self, quotes: Mapping[str | CurveKey, ArrayLike]) -> dict[Node, NDArray[np.float64]]:
        """Copy validated quote vectors into read-only graph inputs."""
        inputs: dict[Node, NDArray[np.float64]] = {}
        for name, values in quotes.items():
            key = str(CurveKey.parse(name))
            if key not in self.quotes:
                owner = f" (it is an alias of '{self.aliases[key]}')" if key in self.aliases else ""
                raise ValueError(f"'{key}' is not a calibration target{owner}")
            if ("quotes", key) in inputs:
                raise ValueError(f"duplicate quotes for '{key}'")
            vector = np.array(values, dtype=np.float64)
            if vector.shape != self.quotes[key].shape:
                raise ValueError(
                    f"'{key}' needs {self.quotes[key].size} quotes in pillar order, got shape {vector.shape}"
                )
            if not np.isfinite(vector).all():
                raise ValueError(f"non-finite calibration quote for '{key}'")
            vector.flags.writeable = False
            inputs["quotes", key] = vector
        return inputs


class CalibrationRun:
    """One set of quotes and the fits solved for it so far. Create it with CalibrationProgram.bind.

    Solves happen on first use. ``run[key]`` solves only the groups that curve
    reads, while ``market`` and ``result`` solve them all. A failed solve raises
    without publishing a market, and leaves completed fits and other runs intact.
    """

    def __init__(self, program: CalibrationProgram, run: Run[Node]) -> None:
        self._program = program
        self._run = run

    @property
    def quotes(self) -> Mapping[str, NDArray[np.float64]]:
        """Read-only quote vectors by target, in ascending pillar order."""
        return MappingProxyType({key: self._run["quotes", key] for key in self._program.quotes})

    def pending(self) -> tuple[Group, ...]:
        """Groups not solved yet, in execution order."""
        return cast(tuple[Group, ...], self._run.pending(*self._program.groups))

    def fork(self, quotes: Mapping[str | CurveKey, ArrayLike]) -> CalibrationRun:
        """Replace quote vectors by target and keep every completed fit they cannot affect.

        Vectors use the layout and units of ``quotes``. Unchanged values trigger
        no work, so a full quote snapshot is a valid argument. Only fits completed
        before the fork are shared: read ``market`` first when creating several
        scenarios. Affected groups start from this run's solution, which shortens
        the solve and moves the answer only within the solver tolerance.
        """
        program = self._program
        changes: dict[Node, object] = dict(program._quote_inputs(quotes))
        moved = [name for name, values in changes.items() if not np.array_equal(values, self._run[name])]
        stale = program._graph.dependents(*moved) if moved else frozenset()
        solved = set(program.groups).difference(self.pending())
        changes.update((("start", group), self._run[group]) for group in solved & stale)
        return CalibrationRun(program, self._run.fork(changes))

    def __getitem__(self, key: str | CurveKey) -> YieldCurve:
        """Return one curve, solving only the groups that own its parameters."""
        program = self._program
        name = str(CurveKey.parse(key))
        if not self.pending():
            return self.market[name]
        owners = program._base.leaf_owner()
        needed = {owners[id(leaf.curve)] for leaf in program._base[name].zero_curve.leaves()}
        groups = [group for group in program.groups if needed.intersection(group)]
        return _assemble(program._base, program._atoms, self._fits(groups).values())[name]

    @property
    def market(self) -> MarketContext:
        """Frozen market with every target fitted to this run's quotes."""
        return self.result.market

    def _fits(self, groups: Sequence[Group]) -> dict[Group, Fit]:
        return cast(dict[Group, Fit], self._run.get(*groups))

    @cached_property
    def result(self) -> CalibrationGraphResult:
        """Final market and fits by target, reusing any completed solve."""
        program = self._program
        fits = self._fits(program.groups)
        if len(fits) == 1:
            fit = fits[program.groups[0]]
            return CalibrationGraphResult(fit.market, dict.fromkeys(program.groups[0], fit))

        market = _assemble(program._base, program._atoms, fits.values())
        results: dict[str, Fit] = {}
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
    batch: QuoteBatch,
    atoms: Mapping[str, ZeroCurve],
) -> None:
    """Register a solver as one graph node, including all its numerical iterations."""
    start = ("start", group)
    quotes = tuple(("quotes", key) for key in group)

    @graph.node(group, "market", "jacobian", start, *quotes, *needs)
    def solve(view: View[Node]) -> Fit:
        market = view["market"]
        if len(needs) == 1:
            market = view[needs[0]].market
        elif needs:
            market = _assemble(market, atoms, (view[dep] for dep in needs))
        if view[start] is not None:
            market = _assemble(market, atoms, (view[start],))
        strip = batch.with_quotes(np.concatenate([view[name] for name in quotes]))
        fit = calibrator.calibrate(market, jacobian=view["jacobian"], batch=strip)
        # Forks share this fit, so an in-place edit must not reach another scenario.
        solved = fit.solver_result
        for values in (solved.x, solved.residual_jacobian, fit.residuals, fit.jacobian):
            if values is not None:
                values.flags.writeable = False
        return fit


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
    """Plan a calibration and compile its quote strips. Supply an as-of date or a starting market.

    Helpers declare targets and curve reads. Optional definitions override the
    interpolation for new curves and register funding aliases. Pre-register a
    composite to fit its owned spread. Registered curves without quotes stay fixed.
    The default GlobalSolver handles single curves and coupled groups alike.
    """
    # Quote risk imports the calibration helpers.
    from quant_toolkit.finance.pricing.risk.jacobian import QuoteJacobian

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
    quotes: dict[str, NDArray[np.float64]] = {}
    pillars: dict[str, NDArray[np.datetime64]] = {}
    for key in sorted(strips):
        if key not in definitions:
            definitions[key] = CurveDefinition(key)
        definition = definitions[key]
        strip = strips[key]
        strip.sort(key=lambda h: h.pillar_date)
        pillars[key] = calibration_pillars(strip, market.origin)
        quotes[key] = np.array([h.quote.value for h in strip], dtype=np.float64)
        if not np.isfinite(quotes[key]).all():
            raise ValueError(f"non-finite calibration quote for '{key}'")
        atoms[key] = definition.starting_curve(market, pillars[key], quotes[key])
        pillars[key].flags.writeable = quotes[key].flags.writeable = False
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
    for key in strips:
        graph.input(("quotes", key), same=np.array_equal)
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
        batch = QuoteBatch(group_helpers)
        if isinstance(solver, GlobalSolver) and not batch.other:
            batch.derivatives = QuoteJacobian(batch, base)
        graph.input(("start", group))
        _register(graph, group, tuple(sorted(needs)), calibrator, batch, atoms)
    graph.freeze()
    order = cast(tuple[Group, ...], graph.plan(*groups.values()).steps)
    return CalibrationProgram(
        order, dependencies, aliases, MappingProxyType(quotes), MappingProxyType(pillars), graph, base, atoms
    )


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
