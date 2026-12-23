"""Numerical diagnostics for a fitted calibration system."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_toolkit.finance.pricing.calibration.solvers import SolverResult


@dataclass(frozen=True)
class CalibrationDiagnostics:
    """Numerical column rank and 2-norm condition number of the full fitted Jacobian.

    The solver residual Jacobian takes precedence, including any custom row
    scaling. For built-in helpers it equals the implied quote Jacobian.
    """

    rank: int
    n_params: int
    condition: float
    warnings: tuple[str, ...]

    def report(self) -> str:
        """Render a summary above the quote rows."""
        summary = f"Jacobian rank {self.rank}/{self.n_params}    Condition number {self.condition:.6g}"
        return "\n".join([summary, *(f"Warning: {message}" for message in self.warnings)])


def calibration_diagnostics(
    result: SolverResult, quote_jacobian: np.ndarray | None, warn_condition: float
) -> CalibrationDiagnostics | None:
    """Reuse one available matrix and one singular value decomposition, without repricing."""
    if not warn_condition >= 1.0:
        raise ValueError("warn_condition must be at least 1")
    matrix = result.residual_jacobian if result.residual_jacobian is not None else quote_jacobian
    if matrix is None:
        return None
    n = result.x.size
    if matrix.ndim != 2 or matrix.shape[1] != n or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError(f"expected a finite calibration Jacobian with {n} columns")

    # Match NumPy's default matrix_rank tolerance without computing a second SVD for cond.
    singular = np.linalg.svd(matrix, compute_uv=False)
    tolerance = singular[0] * max(matrix.shape) * np.finfo(singular.dtype).eps
    rank = int(np.count_nonzero(singular > tolerance))
    condition = float(singular[0]) / float(singular[-1]) if singular[-1] > 0 else float("inf")
    warnings = []
    if rank < n:
        warnings.append(f"rank-deficient Jacobian identifies only {rank} of {n} parameter directions")
    elif condition > warn_condition:
        warnings.append(f"ill-conditioned Jacobian, condition number {condition:.6g} exceeds {warn_condition:.6g}")
    return CalibrationDiagnostics(rank, n, condition, tuple(warnings))
