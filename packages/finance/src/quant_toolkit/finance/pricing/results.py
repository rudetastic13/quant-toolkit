"""Product pricing results, named measures and cashflow reports."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Mapping

import numpy as np

from quant_toolkit.finance.pricing.types import Backend

if TYPE_CHECKING:
    from quant_toolkit.finance.pricing.kernels.inputs import KernelInputs, KernelResult

FloatArray = np.ndarray


def read_measure(result: Any, fields: Mapping[str, str], name: str) -> Any:
    """The value of measure ``name`` on ``result``, or ``None`` when the product does not answer it.

    Parameters
    ----------
    result : object
        A product result.
    fields : mapping of str to str
        Measure name -> attribute path on ``result`` (dotted for nested, ``"greeks.vega"``).
    name : str

    Returns
    -------
    object or None
        ``None`` for a measure outside ``fields`` and for one that was not requested.

    Notes
    -----
    On-demand measures (risk ladders) are computed only when requested and live in
    ``result.extras``, which is read first.
    """
    extras = getattr(result, "extras", None)
    if extras and name in extras:
        return extras[name]
    path = fields.get(name)
    if path is None:
        return None
    value = result
    for part in path.split("."):
        value = getattr(value, part)
    return value


def measures_dict(result: Any, fields: Mapping[str, str], names: Any = None) -> dict[str, Any]:
    """Measures of ``result`` by request name.

    Parameters
    ----------
    result : object
        A product result.
    fields : mapping of str to str
        As for :func:`read_measure`.
    names : iterable of str or None
        ``None`` is everything the result holds (its fields and its on-demand extras).

    Returns
    -------
    dict of str to object
        In the order asked; a measure the product does not answer maps to ``None``.
    """
    if names is None:
        names = [*fields, *(k for k in getattr(result, "extras", {}) if k not in fields)]
    elif isinstance(names, str):
        names = [names]
    return {name: read_measure(result, fields, name) for name in names}


class MeasureResult:
    """Shared request lookup for product results with their own field mappings."""

    fields: ClassVar[dict[str, str]]

    def get(self, measure: str) -> Any:
        """Return a measure by request name, or None if unavailable."""
        return read_measure(self, self.fields, measure)

    def as_dict(self, measures: Iterable[str] | None = None) -> dict[str, Any]:
        """Return measures in request order, defaulting to all fields and computed extras."""
        return measures_dict(self, self.fields, measures)


@dataclass
class CashflowReport:
    """Per-flow detail for inspection/reporting (all arrays aligned, length F)."""

    pay_dates: np.ndarray  # datetime64[D]
    leg: np.ndarray  # leg index per flow
    notional: FloatArray
    rate: FloatArray
    period_frac: FloatArray
    df: FloatArray
    sign: FloatArray
    flow_pv: FloatArray
    is_principal: np.ndarray | None = None  # bool: a principal payment rather than a coupon

    @classmethod
    def from_kernel(cls, inputs: KernelInputs, kernel: KernelResult, flow_legs: np.ndarray) -> CashflowReport:
        """Build a report with one row per flow, copying columns shared across scenarios.

        Older engines can omit payment discount factors. Recover them from signed
        cash and PV where the cash is nonzero, leaving an undefined factor as NaN.
        """
        df = kernel.df
        if df is None:
            cash = inputs.notional * kernel.rate * inputs.period_frac * inputs.sign
            df = np.divide(kernel.flow_pv, cash, out=np.full(cash.shape, np.nan), where=cash != 0.0)
        return cls(
            pay_dates=inputs.pay_dates.copy(),
            leg=flow_legs.copy(),
            notional=inputs.notional.copy(),
            rate=kernel.rate,
            period_frac=inputs.period_frac.copy(),
            df=df,
            sign=inputs.sign.copy(),
            flow_pv=kernel.flow_pv,
            is_principal=inputs.is_principal.copy(),
        )


@dataclass
class PricingResult(MeasureResult):
    """PV per instrument + per leg, with optional cashflow detail."""

    instrument_pv: FloatArray  # (n_instruments,)
    leg_pv: FloatArray  # (n_legs,)
    cashflows: CashflowReport | None = None
    extras: dict[str, Any] = field(default_factory=dict)  # on-demand measures, by request name

    gradient_backend: Backend | None = None
    gradient_method: str | None = None

    fields: ClassVar[dict[str, str]] = {"pv": "instrument_pv", "leg_pvs": "leg_pv", "cashflows": "cashflows"}

    @property
    def value(self) -> FloatArray:
        """PV per instrument, shape (n_instruments,): the number risk differentiates."""
        return self.instrument_pv

    @property
    def pv(self) -> float:
        """Convenience for the single-instrument case."""
        if self.instrument_pv.shape[0] != 1:
            raise ValueError(f"pv is ambiguous for {self.instrument_pv.shape[0]} instruments; index instrument_pv")
        return float(self.instrument_pv[0])
