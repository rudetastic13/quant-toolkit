"""CurveCalibrator — solve the parameters a curve key owns from calibration instruments.

This is the "object that calibrates": it wires a list of single-quote calibration
instruments, a solver and a target definition into one residual closure (trial parameters ->
per-instrument residuals) and hands that to the solver.  The input market is never mutated;
the result carries the solved atom and the market with it in place.

Two cases, one loop:

* **A new curve.**  The target key is not in the market.  The calibrator builds a ``ZeroCurve``
  with one pillar per instrument (continuously compounded Act/365 zero rates, ``DF = exp(-z t)``,
  the origin pinned at ``DF = 1``), solves it, and registers it under the key and under every
  ``discount_keys`` entry (``USD.STDCSA`` for a SOFR OIS curve that funds its own swaps).
* **A registered curve.**  The target key is in the market and owns exactly one atom
  (``market.owned(key)``): the calibrator solves that atom's parameters with everything else
  held, through ``market.with_atom_params``.  Registering ``USD.CME-TERM-SOFR.1M = USD.SOFR.1D +
  spread`` and calibrating the 1M key solves the spread alone: the sequential basis
  bootstrap (OIS, then the 1M basis, then 6M over 1M) is this loop run three times.
  :meth:`CurveDefinition.flat_on_pillars` builds the spread atom on the instruments' pillars.

Each helper names its calibration target separately from the curves used for
projection and discounting. Historical fixings are read from the market.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from quant_toolkit.common.math.interpolation import Flat, Interpolator, Linear
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import CurveInterpolator, CurveSpace, RateExtrapolator, ZeroCurve, dates_to_x
from quant_toolkit.finance.pricing.calibration.batch import QuoteBatch
from quant_toolkit.finance.pricing.calibration.diagnostics import CalibrationDiagnostics, calibration_diagnostics
from quant_toolkit.finance.pricing.calibration.instruments import CalibrationInstrument, FuturesHelper, QuoteKind
from quant_toolkit.finance.pricing.calibration.solvers import GlobalSolver, Solver, SolverResult
from quant_toolkit.finance.pricing.types import Backend

FloatArray = np.ndarray
DateArray = np.ndarray

# Named schemes whose nodes are *local* (a node affects only its adjacent intervals), so a
# sequential bootstrap is valid.  Kept for callers that speak in ``CurveInterpolator``;
# ``CurveDefinition.is_local`` is the actual check and also covers interpolator instances.
LOCAL_INTERPOLATORS = frozenset({CurveInterpolator.LogLinearDF, CurveInterpolator.RateLinear})


def _is_local(scheme: tuple[CurveSpace, Interpolator]) -> bool:
    return isinstance(scheme[1], (Linear, Flat))


@dataclass(frozen=True)
class CurveDefinition:
    """The key being calibrated and, for a curve built from scratch, its mathematical shape.

    Parameters
    ----------
    key : str
        ``'USD.SOFR.1D'`` (projection), ``'USD.CME-TERM-SOFR.1M'``, ``'USD.UST'`` (discount).
    interpolation : CurveInterpolator or Interpolator
        A named scheme (which carries its own space, so ``space`` is ignored) or an
        interpolator instance combined with ``space``.  Used when the key is new to the
        market; a registered key keeps the scheme of the atom it owns.
    space, extrapolation
        As for ``ZeroCurve``; used when the key is new.
    discount_keys : tuple of str
        Discount keys the calibrated curve object also serves while its quotes are priced
        (``('USD.STDCSA',)`` for an OIS curve that funds its own swaps).  Leave empty when the
        market already holds the discount curve (a basis calibration).
    """

    key: str
    interpolation: CurveInterpolator | Interpolator = CurveInterpolator.LogLinearDF
    space: CurveSpace = CurveSpace.LogDF
    extrapolation: RateExtrapolator = RateExtrapolator.FlatForward
    discount_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", str(CurveKey.parse(self.key)))
        object.__setattr__(self, "discount_keys", tuple(str(CurveKey.parse(k)) for k in self.discount_keys))

    @property
    def name(self) -> str:
        return self.key

    @property
    def scheme(self) -> tuple[CurveSpace, Interpolator]:
        if isinstance(self.interpolation, CurveInterpolator):
            return self.interpolation.resolve()
        return self.space, self.interpolation

    @property
    def scheme_label(self) -> str:
        """How the caller named the scheme: the enum member, or ``interpolator in space``."""
        if isinstance(self.interpolation, CurveInterpolator):
            return self.interpolation.name
        return f"{self.interpolation!r} in {self.space.name} space"

    @property
    def is_local(self) -> bool:
        """Whether a node only moves its adjacent intervals (bootstrap-safe)."""
        return _is_local(self.scheme)

    @property
    def is_log_linear(self) -> bool:
        space, interpolator = self.scheme
        return space is CurveSpace.LogDF and interpolator == Linear()

    def zero_curve(self, x: FloatArray, dfs: FloatArray) -> ZeroCurve:
        space, interpolator = self.scheme
        return ZeroCurve(x, dfs, space=space, interpolator=interpolator, extrapolation=self.extrapolation)

    def flat_on_pillars(
        self, market: MarketContext, instruments: Sequence[CalibrationInstrument], rate: float = 0.0
    ) -> ZeroCurve:
        """A flat curve (zero rate ``rate`` everywhere) with one pillar per instrument, in this definition's scheme.

        The starting point of a basis calibration: ``market["USD.CME-TERM-SOFR.1M"] =
        market["USD.SOFR.1D"] + definition.flat_on_pillars(market, helpers)`` registers a spread
        atom the calibrator can then solve.
        """
        pillars = calibration_pillars(sorted(instruments, key=lambda h: h.pillar_date), market.origin)
        x = np.concatenate([[0.0], dates_to_x(market.origin, pillars)])
        dfs = np.exp(-float(rate) * x / 365.0)
        dfs[0] = 1.0
        return self.zero_curve(x, dfs)

    def starting_curve(self, market: MarketContext, pillars: DateArray, quotes: FloatArray) -> ZeroCurve:
        """Return the registered atom or seed a new curve with the ordered decimal quotes."""
        key = self.key
        x_pillars = dates_to_x(market.origin, pillars)
        if key in market:
            atoms = market.owned(key)
            if len(atoms) != 1:
                raise ValueError(
                    f"'{key}' owns {len(atoms)} atoms; a calibration solves exactly one (register the "
                    "curve as base + one spread, or calibrate the components under their own keys)"
                )
            template = atoms[0]
            if not isinstance(template, ZeroCurve) or not np.array_equal(template.x[1:], x_pillars):
                raise ValueError(
                    f"'{key}' owns a curve whose pillars {template.x[1:].tolist()} are not the instruments' "
                    f"{x_pillars.tolist()}; build it with CurveDefinition.flat_on_pillars(market, instruments)"
                )
            return template
        x_nodes = np.concatenate([[0.0], x_pillars])
        dfs = np.concatenate([[1.0], np.exp(-quotes * (x_pillars / 365.0))])
        return self.zero_curve(x_nodes, dfs)

    def bind(self, market: MarketContext, curve: ZeroCurve) -> MarketContext:
        """``market`` with ``curve`` under the target key and under every ``discount_keys`` entry (a new curve)."""
        out = market.with_curve(self.key, curve)
        for key in self.discount_keys:
            out = out.with_curve(key, curve)
        return out


def calibration_pillars(instruments: Sequence[CalibrationInstrument], origin: np.datetime64) -> DateArray:
    """Check the ordered strip has one distinct live pillar per instrument."""
    pillars = np.array([h.pillar_date for h in instruments], dtype="datetime64[D]")
    if np.any(pillars[1:] <= pillars[:-1]):
        raise ValueError("calibration instruments must have strictly increasing pillar dates (one node per instrument)")
    if pillars.size and pillars[0] <= origin:
        raise ValueError(f"all pillar dates must be after the curve origin {origin}")
    return pillars


@dataclass(frozen=True)
class CalibrationRow:
    """One fitted quote, in decimal rates, in the same order as the Jacobian rows."""

    instrument: str
    pillar_date: np.datetime64
    kind: QuoteKind
    quote: float
    implied: float
    projection_keys: tuple[str, ...]
    discount_keys: tuple[str, ...]

    @property
    def residual_bp(self) -> float:
        """Model minus market, in basis points."""
        return (self.implied - self.quote) * 1e4


def calibration_rows(
    helpers: Sequence[CalibrationInstrument],
    pillars: DateArray,
    batch: QuoteBatch,
    residuals: FloatArray,
    market: MarketContext,
) -> tuple[CalibrationRow, ...]:
    """Report implied quotes in the same order as the solver residuals."""
    implied = batch.quotes + residuals
    for i, helper in batch.other:
        # An extension may scale its residual independently of its quoted value.
        implied[i] = helper.implied(market)
    return tuple(
        CalibrationRow(
            instrument=type(h).__name__.removesuffix("Helper"),
            pillar_date=date,
            kind=h.quote.kind,
            quote=float(quote),
            implied=float(value),
            projection_keys=getattr(h, "projection_keys", ()),
            discount_keys=getattr(h, "discount_keys", ()),
        )
        for h, date, quote, value in zip(helpers, pillars, batch.quotes, implied, strict=True)
    )


def calibration_dependencies(market: MarketContext, helpers: Sequence[CalibrationInstrument]) -> dict[str, set[str]]:
    """Resolve projection and discount reads to parameter owners, including composite bases."""
    owners = market.leaf_owner()
    reads = {key: {owners[id(leaf.curve)] for leaf in view.zero_curve.leaves()} for key, view in market.items()}
    dependencies: dict[str, set[str]] = {}
    for helper in helpers:
        target = helper.curve
        keys = (*getattr(helper, "projection_keys", ()), *getattr(helper, "discount_keys", ()))
        needed = dependencies.setdefault(target, set())
        for key in keys:
            if key not in reads:
                raise KeyError(f"fitting '{target}' requires curve '{key}'")
            needed.update(reads[key])
        if keys and not any(target in reads[key] for key in keys):
            raise ValueError(f"{type(helper).__name__} does not read target '{target}'")
        # Callbacks without a declared read set may inspect any curve, so order
        # them after the other targets or solve together when there is a cycle.
        if not keys or (isinstance(helper, FuturesHelper) and callable(helper.convexity)):
            needed.update(owners.values())
        needed.discard(target)
    return dependencies


def solve_quotes(
    solver: Solver,
    batch: QuoteBatch,
    bind: Callable[[FloatArray], MarketContext],
    x0: FloatArray,
    targets: Sequence[str],
) -> SolverResult:
    """Solve in target order, sharing each adjoint pass between SciPy's two callbacks."""
    if not isinstance(solver, GlobalSolver) or batch.other:
        return solver.solve(lambda z: batch.residuals(bind(z)), x0)

    from quant_toolkit.finance.pricing.risk.jacobian import QuoteJacobian

    prepared = batch.derivatives
    cached: tuple[FloatArray, FloatArray, FloatArray] | None = None

    def evaluate(z: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        nonlocal cached, prepared
        if cached is None or not np.array_equal(z, cached[0]):
            trial = bind(z)
            if prepared is None:
                prepared = QuoteJacobian(batch, trial)
            implied, jac = prepared.evaluate(trial, targets=targets)
            cached = z.copy(), implied - batch.quotes, jac
        return cached

    return solver.solve(lambda z: evaluate(z)[1], x0, jacobian=lambda z: evaluate(z)[2])


def quote_matrix(
    batch: QuoteBatch,
    market: MarketContext,
    result: SolverResult,
    targets: Sequence[str],
    backend: Backend | None = None,
) -> FloatArray:
    """Built-in residuals subtract constant quotes, so their Jacobian is also the implied quote Jacobian."""
    if result.residual_jacobian is not None and not batch.other and backend is None:
        return result.residual_jacobian

    from quant_toolkit.finance.pricing.risk.jacobian import QuoteJacobian

    return QuoteJacobian(batch, market).evaluate(market, backend, targets=targets)[1]


@dataclass
class CalibrationResult:
    """The solved curve, the market holding it, and solver diagnostics.

    ``zero_curve`` is the solved atom: the whole curve for a new key, the spread (the owned
    atom) for a registered basis key.  ``market`` is the input market with it in place, frozen;
    nothing in the input was mutated.  ``jacobian`` (only with ``calibrate(..., jacobian=True)``)
    is the ``J_ij = ∂impliedᵢ/∂zⱼ`` at the solution over the solved parameters, from the
    Numba adjoint plus central bumps for callable futures adjustments. This provides the
    change-of-variables from pillar risk to market-quote risk, ``(∂V/∂z) · J⁻¹`` (see
    ``quant_toolkit.finance.pricing.risk``).
    """

    zero_curve: ZeroCurve
    origin: np.datetime64
    solver_result: SolverResult
    pillar_dates: DateArray
    residuals: FloatArray
    market: MarketContext
    jacobian: FloatArray | None = None
    target: str = ""
    solver: str = ""
    rows: tuple[CalibrationRow, ...] = ()
    diagnostics: CalibrationDiagnostics | None = None

    @property
    def dependencies(self) -> tuple[str, ...]:
        """Upstream parameter owners, excluding the fitted block and its aliases."""
        owners = self.market.leaf_owner()
        keys = {key for row in self.rows for key in (*row.projection_keys, *row.discount_keys)}
        blocks = {owners[id(leaf.curve)] for key in keys for leaf in self.market[key].zero_curve.leaves()}
        return tuple(sorted(blocks - {self.target}))

    def report(self) -> str:
        """Render the fitted strip for a console. Use ``rows`` for structured access."""
        discounts = sorted({key for row in self.rows for key in row.discount_keys})
        projections = sorted({key for row in self.rows for key in row.projection_keys})
        lines = [
            f"Target: {self.target}",
            f"Projection: {', '.join(projections) or '-'}",
            f"Discounting: {', '.join(discounts) or '-'}",
            f"Dependencies: {', '.join(self.dependencies) or '-'}",
            f"Solver: {self.solver}    Converged: {self.solver_result.converged}",
        ]
        if self.diagnostics is not None:
            lines.append(self.diagnostics.report())
        lines.extend(["", "Pillar      Instrument    Measure          Market      Implied   Residual (bp)"])
        for row in self.rows:
            lines.append(
                f"{row.pillar_date}  {row.instrument:<12}  {row.kind.name:<12}"
                f"{row.quote:12.8f} {row.implied:12.8f} {row.residual_bp:15.6g}"
            )
        return "\n".join(lines)


@dataclass
class CurveCalibrator:
    """Calibrate one key from single-quote instruments against a base market.

    A condition number above warn_condition is recorded in the result when
    the solver or a requested quote calculation provides a Jacobian.
    """

    instruments: Sequence[CalibrationInstrument]
    solver: Solver
    target: CurveDefinition
    warn_condition: float = 1e4

    def calibrate(
        self,
        market: MarketContext,
        *,
        jacobian: bool = False,
        jacobian_backend: Backend | None = None,
        batch: QuoteBatch | None = None,
    ) -> CalibrationResult:
        """Solve for the target key.

        ``jacobian=True`` additionally captures ``∂implied/∂z`` at the solution.  The default
        Numba path uses the curve's exact affine map and the hand-written swap adjoint, for
        any interpolation scheme; pass ``jacobian_backend=Backend.Jax`` only for validation
        against traced autodiff (log-linear DF atoms only).

        ``batch`` supplies the instruments already compiled in pillar order. Its quotes
        take precedence over the instruments' own.
        """
        if jacobian_backend is not None:
            jacobian_backend = Backend(jacobian_backend)
        helpers = list(self.instruments)
        if not helpers:
            raise ValueError("CurveCalibrator requires at least one instrument")
        key = self.target.key
        supplied = {key}
        if key not in market:
            supplied.update(self.target.discount_keys)
        indirect = []
        for h in helpers:
            if h.curve != key:
                raise ValueError(f"instrument targets curve '{h.curve}' but the calibration target is '{key}'")

            projections = getattr(h, "projection_keys", ())
            discounts = getattr(h, "discount_keys", ())
            if (projections or discounts) and key not in projections + discounts:
                # An alias or a composite may read the target through its owned atom.
                if key in market:
                    indirect.append(h)
                elif not supplied.intersection(discounts):
                    raise ValueError(f"{type(h).__name__} does not read target '{key}' for projection or discounting")
            for role, keys in (("projection", projections), ("discount", discounts)):
                for name in keys:
                    if name not in supplied and name not in market:
                        raise KeyError(f"{type(h).__name__} fitting '{key}' requires {role} curve '{name}'")

        if indirect:
            calibration_dependencies(market, indirect)
        helpers.sort(key=lambda h: h.pillar_date)
        origin = market.origin
        pillars = calibration_pillars(helpers, origin)
        if batch is None:
            batch = QuoteBatch(helpers)

        template = self.target.starting_curve(market, pillars, batch.quotes)
        scheme = template.scheme
        if key in market:
            scheme_label = f"{scheme[1]!r} in {scheme[0].name} space"
            x0 = template.params

            def bind(z: FloatArray) -> MarketContext:
                return market.with_atom_params(((template, z),))
        else:
            scheme_label = self.target.scheme_label
            x0 = batch.quotes.copy()

            def bind(z: FloatArray) -> MarketContext:
                return self.target.bind(market, template.with_params(z))

        if self.solver.requires_local_interpolation and not _is_local(scheme):
            local = ", ".join(i.name for i in LOCAL_INTERPOLATORS)
            raise ValueError(
                f"{type(self.solver).__name__} requires a local interpolator (Linear or Flat in "
                f"either space, e.g. {local}); got {scheme_label}"
            )
        is_log_linear = scheme[0] is CurveSpace.LogDF and scheme[1] == Linear()
        if jacobian and jacobian_backend == Backend.Jax and not is_log_linear:
            raise NotImplementedError(
                "calibrate(jacobian_backend=Backend.Jax) requires CurveInterpolator.LogLinearDF "
                f"(the JAX curve model does not support {scheme_label}); use the default Numba Jacobian backend"
            )

        sr = solve_quotes(self.solver, batch, bind, x0, (key,))
        if not sr.converged:
            raise RuntimeError(f"calibration did not converge: max|residual|={sr.max_abs_residual:.3e} ({sr.message})")

        out = bind(sr.x)
        curve = out.owned(key)[0]  # the solved atom as the market holds it
        residuals = batch.residuals(out)
        rows = calibration_rows(helpers, pillars, batch, residuals, out)

        jac = None
        if jacobian:
            if jacobian_backend == Backend.Jax:
                from quant_toolkit.finance.pricing.engines.jax.calibration import calibration_jacobian

                jac = calibration_jacobian(helpers, key, out, out[key])
            else:
                jac = quote_matrix(batch, out, sr, (key,), jacobian_backend)

        return CalibrationResult(
            zero_curve=curve,
            origin=origin,
            solver_result=sr,
            pillar_dates=pillars,
            residuals=residuals,
            market=out,
            jacobian=jac,
            target=key,
            solver=type(self.solver).__name__,
            rows=rows,
            diagnostics=calibration_diagnostics(sr, jac, self.warn_condition),
        )
