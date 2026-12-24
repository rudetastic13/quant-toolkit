"""``QuantToolkit.Pricing.*`` worksheet functions (xlOil): price instrument handles off a calibrated market.

``Portfolio`` compiles a set of instruments, of any mix of products, once and returns a handle; ``Calculate`` asks that
portfolio for any list of measures against a market, one column each. ``PresentValue`` and
``DV01`` are the single-measure shortcuts, and take either a ``Portfolio`` handle or the
instrument handles themselves.
"""
from __future__ import annotations

import numpy as np

from quant_toolkit.xl.solver import market_of
from quant_toolkit.xl.core import book, handles
from quant_toolkit.xl.core.convert import given
from quant_toolkit.xl.core.register import xl_func


def _column(values) -> np.ndarray:
    """A per-position result as the column Excel spills.

    Parameters
    ----------
    values : array_like of float, shape (n,)

    Returns
    -------
    ndarray of float64, shape (n, 1)
    """
    return np.asarray(values, dtype=np.float64).reshape(-1, 1)


@xl_func("Pricing")
def Portfolio(Instruments):  # noqa: N802, N803
    """Compile a set of instruments once, for repeated pricing and risk.

    Returns a Portfolio handle that Calculate, PresentValue, DV01 and RiskReport accept.

    Parameters
    ----------
    Instruments : range
        Handles from the IRProducts functions, any mix of products: one cell, a range, or a List handle. Empty
        cells are skipped.

    Returns
    -------
    str
        A Portfolio handle ("Portfolio;;;3963abe45079"). The same instruments in the same order give
        the same handle.

    Raises
    ------
    TypeError
        If an element is not an instrument.
    ValueError
        If there are no instruments.

    Notes
    -----
    The portfolio is independent of the market: one handle can be priced against any number
    of calibrations without recompiling.
    """
    compiled = book.compile_book(Instruments)
    return handles.store("Portfolio", compiled, *(s.to_json(indent=None) for s in compiled.positions))


@xl_func("Pricing")
def Calculate(Portfolio, Market, Measures, CurveKey=None, RiskTemplate=None):  # noqa: N802, N803
    """Requested measures for each position of a portfolio.

    Returns a table: a header row, then one row per position, one or more columns per measure.

    Parameters
    ----------
    Portfolio : str or range
        A Portfolio handle, or instrument handles (compiled on the spot).
    Market : str
        A Calibration handle.
    Measures : str or range
        Measure names: PV, LegPV, DV01, Index01, Funding01, KeyRate01, Quote01, Unexplained01, ParCoupon,
        ParSpread, Price, Rate, Forward, Volatility, Delta, Gamma, Vega. Columns follow the order given.
    CurveKey : str, optional
        The curve whose rates move for DV01, Index01, Funding01 and KeyRate01; every other curve's
        rates stay put. Every curve if omitted.
    RiskTemplate : str, optional
        A RiskTemplate handle for Quote01 and Unexplained01. The calibration's own quotes if omitted.

    Returns
    -------
    table
        ``PV``: present value; for a future, P&L since its entry price (0 without one).
        ``LegPV``: ReceiveLegPV and PayLegPV. ``DV01``: PV change for rates +1bp, on ``CurveKey``
        or on every curve together. ``Index01`` and ``Funding01``: the parts of DV01 that come from
        projecting the floating rate and from discounting; blank for a swaption, which is not split.
        ``KeyRate01``: one column per pillar of each curve. ``Quote01``: one column per template quote,
        PV change for +1bp on that quote. ``Unexplained01``: pillar risk the template does not
        explain, summed.

        ``ParCoupon``: fixed rate that makes the PV zero. ``ParSpread``: the same for a basis
        swap's spread. ``Price`` and ``Rate``: a future's model price and rate. ``Forward``,
        ``Volatility``, ``Delta``, ``Gamma``, ``Vega``: a swaption's forward swap rate, the vol
        used, and PV derivatives to the forward and the vol, per 1.00. These are blank for a
        product that does not have them.

    Raises
    ------
    ValueError
        If no measure is given or a name is not recognised.

    Notes
    -----
    All 01 measures are the PV change for rates up one basis point, so a receiver is negative.
    ``DV01`` without a ``CurveKey`` is the sum of ``DV01`` for each curve, and of the ``KeyRate01``
    columns. This holds however a curve was built, SpreadOver included.
    Swaption risk to the curve holds the vol at the strike fixed.

    Examples
    --------
    ``=QuantToolkit.Pricing.Calculate(B7, B6, {"PV","DV01"})``
    """
    state = handles.load(Market)
    market, key = market_of(state, CurveKey)
    key = key if given(CurveKey) else None
    names = [str(m) for m in handles.flatten(Measures) if given(m)]
    if not names:
        raise ValueError(f"no measures requested: use {book.MEASURE_NAMES}")
    return book.calculate(book.book_of(Portfolio), market, names, key, book.template_of(RiskTemplate, state))


@xl_func("Pricing")
def PresentValue(Instruments, Market):  # noqa: N802, N803
    """Present value of each instrument, as a column.

    Parameters
    ----------
    Instruments : str or range
        A Portfolio handle, an instrument handle, a range of them, or a List handle.
    Market : str
        A Calibration handle.

    Returns
    -------
    column of float
        One value per instrument, in the order given, in its own currency. A future's value is
        its P&L since the entry price, or 0 without one.
    """
    market, _ = market_of(handles.load(Market))
    return _column(book.book_of(Instruments).price(market).value)


@xl_func("Pricing")
def DV01(Instruments, Market, CurveKey=None):  # noqa: N802, N803
    """PV change of each instrument for rates up one basis point, as a column.

    Parameters
    ----------
    Instruments : str or range
        A Portfolio handle, an instrument handle, a range of them, or a List handle.
    Market : str
        A Calibration handle.
    CurveKey : str, optional
        Move only that curve's rates, e.g. "USD.SOFR.1D", with every other curve's unchanged.
        Every curve together if omitted, which is the sum over the curves.

    Returns
    -------
    column of float
        One value per instrument, in the order given. A receiver is negative, a payer positive.

    Notes
    -----
    The bump is +1bp on the zero rate at every pillar, computed analytically (not by repricing).
    The result does not depend on whether a curve was solved outright or with SpreadOver.
    """
    market, key = market_of(handles.load(Market), CurveKey)
    risk = book.by_curve(book.book_of(Instruments).price(market, ["zero_ladder"]).pillar_risk, market)
    return _column(book.dv01(risk, market, key if given(CurveKey) else None))
