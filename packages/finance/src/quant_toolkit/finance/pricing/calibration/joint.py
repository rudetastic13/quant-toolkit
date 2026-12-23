"""Simultaneous calibration of explicitly selected curve targets."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.curves import ZeroCurve
from quant_toolkit.finance.pricing.calibration.batch import QuoteBatch
from quant_toolkit.finance.pricing.calibration.calibrator import (
    CalibrationRow,
    CurveDefinition,
    calibration_pillars,
    calibration_rows,
    quote_matrix,
    solve_quotes,
)
from quant_toolkit.finance.pricing.calibration.diagnostics import CalibrationDiagnostics, calibration_diagnostics
from quant_toolkit.finance.pricing.calibration.instruments import CalibrationInstrument
from quant_toolkit.finance.pricing.calibration.solvers import Solver, SolverResult


@dataclass
class JointCalibrationResult:
    """One frozen market and diagnostics for the entire solve.

    Each target's slice indexes rows, residuals, solved zero rates and both
    axes of the optional quote Jacobian. Targets follow declaration order,
    then ascending pillar date within each target.
    """

    market: MarketContext
    solver_result: SolverResult
    slices: dict[str, slice]
    rows: tuple[CalibrationRow, ...]
    residuals: np.ndarray
    jacobian: np.ndarray | None = None
    diagnostics: CalibrationDiagnostics | None = None

    def report(self) -> str:
        """Show the fitted quotes and errors in basis points by target."""
        lines = ["Target              Pillar      Instrument          Market      Implied   Residual (bp)"]
        if self.diagnostics is not None:
            lines.insert(0, self.diagnostics.report())
        for key, block in self.slices.items():
            for row in self.rows[block]:
                lines.append(
                    f"{key:<19} {row.pillar_date}  {row.instrument:<12}"
                    f"{row.quote:14.8f} {row.implied:12.8f} {row.residual_bp:15.6g}"
                )
        return "\n".join(lines)


def _validate_reads(market: MarketContext, helpers: Sequence[CalibrationInstrument]) -> None:
    """Resolve aliases and composite dependencies after registering all targets."""
    owners = market.leaf_owner()
    reads = {key: {owners[id(leaf.curve)] for leaf in view.zero_curve.leaves()} for key, view in market.items()}
    for helper in helpers:
        keys = (*getattr(helper, "projection_keys", ()), *getattr(helper, "discount_keys", ()))
        for key in keys:
            if key not in reads:
                raise KeyError(f"fitting '{helper.curve}' requires curve '{key}'")
        if keys and not any(helper.curve in reads[key] for key in keys):
            raise ValueError(f"{type(helper).__name__} does not read target '{helper.curve}'")


@dataclass
class JointCalibrator:
    """Fit one owned zero curve per target in a single global solve.

    Parameters
    ----------
    instruments : sequence of CalibrationInstrument
        Each quote names its target and supplies one live pillar for it.
    targets : sequence of CurveDefinition
        New targets supply their declared discount aliases. Pre-register a
        composite to fit its owned spread alongside other curves.
    solver : Solver
        A simultaneous solver such as GlobalSolver.
    warn_condition : float
        Record a warning when the full Jacobian condition number exceeds this value.
    """

    instruments: Sequence[CalibrationInstrument]
    targets: Sequence[CurveDefinition]
    solver: Solver
    warn_condition: float = 1e4

    def calibrate(self, market: MarketContext, *, jacobian: bool = False) -> JointCalibrationResult:
        """Fit all targets together, holding other market parameters fixed.

        Request the full matrix of implied quote derivatives per unit zero
        rate with jacobian=True. GlobalSolver reuses its final Jacobian for built-in helpers.
        """
        if self.solver.requires_local_interpolation:
            raise ValueError("joint calibration requires a simultaneous solver")
        groups: dict[str, list[CalibrationInstrument]] = {target.key: [] for target in self.targets}
        if not groups or len(groups) != len(self.targets):
            raise ValueError("joint calibration requires nonempty, distinct targets")
        for helper in self.instruments:
            if helper.curve not in groups:
                raise ValueError(f"undeclared calibration target '{helper.curve}'")
            groups[helper.curve].append(helper)

        helpers: list[CalibrationInstrument] = []
        slices: dict[str, slice] = {}
        pillars: list[np.ndarray] = []
        for key, strip in groups.items():
            if not strip:
                raise ValueError(f"no instruments for target '{key}'")
            strip.sort(key=lambda h: h.pillar_date)
            pillars.append(calibration_pillars(strip, market.origin))
            slices[key] = slice(len(helpers), len(helpers) + len(strip))
            helpers.extend(strip)

        dates = np.concatenate(pillars)
        batch = QuoteBatch(helpers)
        base = market
        x0 = batch.quotes.copy()
        blocks: list[tuple[ZeroCurve, slice]] = []
        for target in self.targets:
            key = target.key
            block = slices[key]
            curve = target.starting_curve(market, dates[block], batch.quotes[block])
            blocks.append((curve, block))
            if key in market:
                x0[block] = curve.params
            else:
                base = base.with_curve(key, curve)
            for alias in target.discount_keys:
                if not CurveKey.parse(alias).is_discount or alias in groups:
                    raise ValueError(f"invalid discount alias '{alias}' for '{key}'")
                if alias in base and base[alias].zero_curve is not base[key].zero_curve:
                    raise ValueError(f"conflicting discount alias '{alias}' for '{key}'")
                if alias not in base:
                    base = base.with_curve(alias, base[key].zero_curve)
        _validate_reads(base, helpers)

        def bind(z: np.ndarray) -> MarketContext:
            return base.with_atom_params((curve, z[block]) for curve, block in blocks)

        result = solve_quotes(self.solver, batch, bind, x0, tuple(slices))
        if not result.converged or not np.isfinite(result.x).all():
            raise RuntimeError(f"joint calibration did not converge: {result.max_abs_residual:.3e} ({result.message})")
        fitted = bind(result.x)
        errors = batch.residuals(fitted)
        rows = calibration_rows(helpers, dates, batch, errors, fitted)
        if not np.isfinite(errors).all() or not all(np.isfinite(row.implied) for row in rows):
            raise RuntimeError("joint calibration produced non-finite quotes or residuals")

        matrix = None
        if jacobian:
            # Custom residuals can scale the quote error, so their solver derivatives need not be quote derivatives.
            if batch.other:
                matrix = _quote_jacobian(bind, batch, result.x)
            else:
                matrix = quote_matrix(batch, fitted, result, tuple(slices))
        diagnostics = calibration_diagnostics(result, matrix, self.warn_condition)
        if diagnostics is not None and diagnostics.rank < diagnostics.n_params:
            raise RuntimeError(
                f"rank-deficient joint calibration for {', '.join(slices)} "
                f"(rank {diagnostics.rank}/{diagnostics.n_params})"
            )
        return JointCalibrationResult(fitted, result, slices, rows, errors, matrix, diagnostics)


def _quote_jacobian(bind: Callable[[np.ndarray], MarketContext], batch: QuoteBatch, z: np.ndarray) -> np.ndarray:
    """Central differences of decimal implied quotes, including custom scaled residuals."""

    def implied(params: np.ndarray) -> np.ndarray:
        trial = bind(params)
        values = batch.quotes + batch.residuals(trial)
        for row, helper in batch.other:
            values[row] = helper.implied(trial)
        return values

    step = 1e-5
    matrix = np.empty((z.size, z.size))
    shift = np.zeros_like(z)
    for column in range(z.size):
        shift[column] = step
        matrix[:, column] = (implied(z + shift) - implied(z - shift)) / (2 * step)
        shift[column] = 0.0
    return matrix
