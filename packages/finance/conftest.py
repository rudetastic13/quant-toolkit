"""Keep standalone finance coverage separate from the repository-wide report."""

from __future__ import annotations

from pathlib import Path

import pytest

_SUB_PROJECT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SUB_PROJECT_DIR.parent.parent
_COV_REPORT_DIR = str(_PROJECT_ROOT / "cov-reports" / _SUB_PROJECT_DIR.name)


def pytest_configure(config: pytest.Config) -> None:
    """Set the default HTML destination only for this package's pytest invocation."""
    ini_path = config.inipath
    if ini_path is None or ini_path.resolve().parent != _SUB_PROJECT_DIR:
        return
    cov_report: dict[str, str | None] | None = config.getoption("cov_report", default=None)
    if cov_report is None:
        return
    if "html" in cov_report and cov_report["html"] is None:
        cov_report["html"] = _COV_REPORT_DIR
