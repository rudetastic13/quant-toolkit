"""Curve calibration: build market curves from single-quote instruments and a solver.

Sits beside :mod:`quant_toolkit.finance.pricing` and uses its compiled programs and gradients. Risk is
built on top: a :class:`~quant_toolkit.finance.pricing.risk.RiskTemplate` borrows the quote instruments
and their Jacobian, but takes any market and any instruments. Nothing here imports the risk layer.
"""
from quant_toolkit.finance.calibration.solvers import (
    Bootstrapper,
    GlobalSolver,
    ResidualFn,
    Solver,
    SolverResult,
)
from quant_toolkit.finance.calibration.instruments import (
    CalibrationInstrument,
    DepositHelper,
    FraHelper,
    FuturesHelper,
    Quote,
    QuoteKind,
    SpreadHelper,
    SwapHelper,
    deposit_helper,
    fra_helper,
    futures_helper,
    spread_helper,
    swap_helper,
)
from quant_toolkit.finance.calibration.diagnostics import CalibrationDiagnostics
from quant_toolkit.finance.calibration.calibrator import (
    CalibrationResult,
    CalibrationRow,
    CurveCalibrator,
    CurveDefinition,
    LOCAL_INTERPOLATORS,
)
from quant_toolkit.finance.calibration.joint import JointCalibrationResult, JointCalibrator

from quant_toolkit.finance.calibration.program import (
    CalibrationGraphResult,
    CalibrationProgram,
    CalibrationRun,
    calibrate,
    compile_calibration,
)

__all__ = [
    "calibrate",
    "compile_calibration",
    "CalibrationProgram",
    "CalibrationRun",
    "CalibrationGraphResult",
    # solvers
    "ResidualFn",
    "SolverResult",
    "Solver",
    "GlobalSolver",
    "Bootstrapper",
    # instruments
    "QuoteKind",
    "Quote",
    "CalibrationInstrument",
    "DepositHelper",
    "FraHelper",
    "FuturesHelper",
    "SpreadHelper",
    "SwapHelper",
    "deposit_helper",
    "fra_helper",
    "futures_helper",
    "spread_helper",
    "swap_helper",
    # calibrator
    "CurveDefinition",
    "CalibrationResult",
    "CalibrationDiagnostics",
    "CalibrationRow",
    "CurveCalibrator",
    "JointCalibrationResult",
    "JointCalibrator",
    "LOCAL_INTERPOLATORS",
]
