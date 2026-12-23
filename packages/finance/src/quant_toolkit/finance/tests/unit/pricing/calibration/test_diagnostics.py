"""Known singular values isolate the calibration warning and numerical rank rules."""

import numpy as np
import pytest

from quant_toolkit.finance.pricing.calibration import SolverResult
from quant_toolkit.finance.pricing.calibration.diagnostics import calibration_diagnostics

pytestmark = [pytest.mark.unit, pytest.mark.calibration]


@pytest.mark.parametrize(
    ("small", "rank", "warning"),
    [
        (1e-4, 2, None),
        (1e-5, 2, "ill-conditioned"),
        (np.finfo(float).eps, 1, "rank-deficient"),
        (0.0, 1, "rank-deficient"),
    ],
)
def test_diagonal_system(small, rank, warning):
    result = SolverResult(np.zeros(2), True, 1, 0.0, residual_jacobian=np.diag([1.0, small]))
    diagnostics = calibration_diagnostics(result, None, 1e4)
    assert diagnostics.rank == rank
    assert diagnostics.condition == (1.0 / small if small else np.inf)
    if warning is None:
        assert diagnostics.warnings == ()
    else:
        assert warning in diagnostics.warnings[0]


def test_bad_inputs_do_not_produce_misleading_diagnostics():
    result = SolverResult(np.zeros(2), True, 1, 0.0)
    with pytest.raises(ValueError, match="warn_condition"):
        calibration_diagnostics(result, np.eye(2), np.nan)
    with pytest.raises(ValueError, match="finite calibration Jacobian"):
        calibration_diagnostics(result, np.diag([1.0, np.nan]), 1e4)
