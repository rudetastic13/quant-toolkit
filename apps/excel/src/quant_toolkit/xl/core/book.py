"""The compiled book behind a ``Portfolio`` handle, and the measures that can be requested of it.

A book is compiled once and repriced against any market, so a sheet that reprices the same
positions under several calibrations compiles once. It can mix products: each product's pricer
compiles and prices its own positions, in one pass for every measure in a request, and the
results come back in the order the positions were given.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from quant_toolkit.finance.instruments import Priceable, compile_instruments, pricer_class
from quant_toolkit.finance.pricing.engines.layout import ParamLayout
from quant_toolkit.finance.pricing.risk import PillarRisk, QuoteRisk, RiskTemplate
from quant_toolkit.finance.products import SofrFuture

from quant_toolkit.xl.core import handles
from quant_toolkit.xl.core.convert import given

BP = 1e-4
# Measures the library reports as one number per position, by worksheet name. A product that does
# not answer one leaves the cell blank.
PER_POSITION = {
    "ParCoupon": "par_coupon",
    "ParSpread": "par_spread",
    "Price": "price",
    "Rate": "rate",
    "Forward": "forward",
    "Volatility": "volatility",
    "Delta": "delta",
    "Gamma": "gamma",
    "Vega": "vega",
}
MEASURE_NAMES = ", ".join(
    ("PV", "LegPV", "DV01", "Index01", "Funding01", "KeyRate01", "Quote01", "Unexplained01", *PER_POSITION)
)


@dataclass(frozen=True)
class Book:
    """What a ``Portfolio`` handle holds.

    Attributes
    ----------
    positions : tuple of Priceable
        The instruments, in the order given; every per-position result is in this order.
    groups : tuple of (ndarray of int, Program)
        One compiled program per pricer, with the positions it holds.
    """

    positions: tuple
    groups: tuple

    def price(self, market, measures=("pv",)) -> Priced:
        """Price every position, each product in one pass.

        Parameters
        ----------
        market : MarketContext
        measures : iterable of str
            Library measure names. A product skips the ones it does not answer.

        Returns
        -------
        Priced
        """
        return Priced(self, tuple((rows, program.price(market, measures)) for rows, program in self.groups))


@dataclass(frozen=True)
class Priced:
    """A book's results at one market, read back in position order.

    Attributes
    ----------
    book : Book
    results : tuple of (ndarray of int, result)
        Each product's own result type, with the positions it covers.
    """

    book: Book
    results: tuple

    @property
    def value(self) -> np.ndarray:
        """The value of each position, shape (n_positions,).

        PV, or for a future the margined P&L since its entry price (0 without one).
        """
        out = np.empty(len(self.book.positions))
        for rows, result in self.results:
            out[rows] = result.value
        return out

    def column(self, name: str) -> np.ndarray:
        """A measure with one number per position, blank for a product that does not have it.

        Parameters
        ----------
        name : str
            One of the library measures the book was priced for.

        Returns
        -------
        ndarray of object, shape (n_positions, 1)
        """
        out = np.full((len(self.book.positions), 1), "", dtype=object)
        for rows, result in self.results:
            answer = result.get(name)
            if answer is not None:
                known = ~np.isnan(answer)
                out[rows[known], 0] = answer[known]
        return out

    @cached_property
    def pillar_risk(self) -> PillarRisk:
        """Risk of each position to every curve pillar some position reads. Needs ``zero_ladder``."""
        return self._merged([result.get("zero_ladder") for _, result in self.results])

    def risk_through(self, name: str) -> PillarRisk:
        """The part of ``pillar_risk`` that comes through projection, or through discounting.

        A future is margined daily and never discounted, so all of its risk is projection.

        Parameters
        ----------
        name : {"index_ladder", "funding_ladder"}
            Projection or discounting. The book must be priced for it and for ``zero_ladder``.

        Returns
        -------
        PillarRisk
            The two parts add up to ``pillar_risk``. ``nan`` on the curves of a product the library
            does not split (swaptions).
        """
        parts = []
        for rows, result in self.results:
            part = result.get(name)
            if part is None:
                total = result.get("zero_ladder")
                if not isinstance(self.book.positions[rows[0]], SofrFuture):
                    part = replace(total, values=np.full_like(total.values, np.nan))
                elif name == "index_ladder":
                    part = total
                else:
                    part = replace(total, values=np.zeros_like(total.values))
            parts.append(part)
        return self._merged(parts)

    def _merged(self, parts: list[PillarRisk]) -> PillarRisk:
        """One risk per product, in the order of ``results``, as one risk in position order."""
        dates = {curve: part.pillar_dates[curve] for part in parts for curve in part.curves}
        parts = [part.aligned(tuple(dates), dates) for part in parts]
        values = np.empty((len(self.book.positions), parts[0].n_params))
        for (rows, _), part in zip(self.results, parts):
            values[rows] = part.values
        return replace(parts[0], values=values, pv=self.value)


def positions_of(values) -> list:
    """Instruments from a cell, a range, or ``List`` handles.

    Parameters
    ----------
    values : str or ndarray
        A handle from the IRProducts functions, or a 2-D range of them. A ``List`` handle is
        expanded in place; empty cells are skipped.

    Returns
    -------
    list of Priceable
        In the order given.

    Raises
    ------
    TypeError
        If any element is not an instrument.
    ValueError
        If nothing is left after skipping empty cells.
    """
    positions: list = []
    for item in handles.flatten(values):
        if isinstance(item, list):
            positions.extend(item)
        elif given(item):
            positions.append(item)
    bad = [p for p in positions if not isinstance(p, Priceable)]
    if bad:
        raise TypeError(f"{type(bad[0]).__name__} is not an instrument: pass handles from QuantToolkit.IRProducts")
    if not positions:
        raise ValueError("no instruments to price")
    return positions


def compile_book(values) -> Book:
    """Compile instrument handles into a book.

    Parameters
    ----------
    values : str or ndarray
        As for :func:`positions_of`.

    Returns
    -------
    Book
    """
    positions = positions_of(values)
    rows_of: dict[type, list[int]] = {}
    for i, position in enumerate(positions):
        rows_of.setdefault(pricer_class(type(position)), []).append(i)
    groups = ((np.array(rows), compile_instruments([positions[i] for i in rows])) for rows in rows_of.values())
    return Book(tuple(positions), tuple(groups))


def book_of(values) -> Book:
    """The book behind a worksheet argument.

    Parameters
    ----------
    values : str or ndarray
        A ``Portfolio`` handle, or anything :func:`positions_of` accepts.

    Returns
    -------
    Book
        The stored book for a ``Portfolio`` handle; otherwise one compiled on the spot.
    """
    if isinstance(values, str) and values.startswith(f"Portfolio{handles.SEP}"):
        return handles.load(values)
    return compile_book(values)


def template_of(value, state) -> RiskTemplate:
    """The risk template behind an optional worksheet argument.

    Parameters
    ----------
    value : str or None
        A ``RiskTemplate`` handle, or ``None`` / an empty string if omitted.
    state : CalibrationState
        The calibration being reported against.

    Returns
    -------
    RiskTemplate
        The stored template, or the identity template over ``state.quotes`` if ``value`` was omitted.
    """
    if given(value):
        return handles.load(value, "RiskTemplate")
    return RiskTemplate.identity(state.quotes, name="calibration quotes")


def by_curve(risk: PillarRisk, market) -> PillarRisk:
    """A risk restated so that each column moves one curve's zero rate and no other curve's.

    The library reports risk to the parameters curves are built from. A curve solved as a spread
    over another shares its base curve's parameters, so a move in those moves both curves. Here
    the columns are the zero rates of each whole curve at its own pillars, which makes the result
    independent of how a curve was built and lets the columns be added.

    Parameters
    ----------
    risk : PillarRisk
        The book's risk at ``market``, as the library reports it.
    market : MarketContext

    Returns
    -------
    PillarRisk
        The same positions and pillars. A curve built on its own, with nothing built over it, is unchanged.

    Notes
    -----
    A curve's zero rates ``r`` are affine in the parameters ``z``, ``dr = J dz``, so
    ``dPV/dr = dPV/dz J^-1``. ``J`` is the identity except where a spread curve reads its base.
    """
    layout = ParamLayout.build(market, risk.curves)
    risk = risk.aligned(layout.blocks, risk.pillar_dates)
    jacobian = np.zeros((risk.n_params, risk.n_params))
    for curve in layout.blocks:
        years = layout.pillar_years(curve)
        _, log_df = market[curve].zero_curve.log_df_affine(years * 365.0)
        np.add.at(jacobian[layout.block_slices[curve]], (slice(None), layout.column_maps[curve]), -log_df / years[:, None])
    return replace(risk, values=np.linalg.solve(jacobian.T, risk.values.T).T)


def key_ladder(risk: PillarRisk, market, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Risk to the pillars of one curve, every other curve's rates unchanged.

    Parameters
    ----------
    risk : PillarRisk
        The book's risk at ``market``, from :func:`by_curve`.
    market : MarketContext
    key : str
        A curve key in the market; a discount key reports the curve it is an alias of.

    Returns
    -------
    pillar_dates : ndarray of datetime64[D], shape (n_pillars,)
    ladder : ndarray of float64, shape (n_positions, n_pillars)
        PV change for +1bp on each pillar's zero rate; zero if no position reads the curve.
    """
    layout = ParamLayout.build(market, [key])
    block, dates = layout.block_of(key), layout.pillar_dates(key)
    return dates, risk.aligned((block,), {block: dates}).dv01


def dv01(risk: PillarRisk, market, key: str | None) -> np.ndarray:
    """Parallel DV01 per position.

    Parameters
    ----------
    risk : PillarRisk
        The book's risk at ``market``, from :func:`by_curve`.
    market : MarketContext
    key : str or None
        Move only this curve's rates, or every curve's together if ``None``. The result for
        ``None`` is the sum of the results for each curve.

    Returns
    -------
    ndarray of float64, shape (n_positions,)
        PV change for +1bp on each of those zero rates.
    """
    ladder = risk.dv01 if key is None else key_ladder(risk, market, key)[1]
    return ladder.sum(axis=1)


# -- measures: request -> (column headers, values (N, k)) ---------------------------------------------


@dataclass(frozen=True)
class Request:
    """What the measures of one ``Calculate`` call read.

    Attributes
    ----------
    priced : Priced
        The book, priced for every library measure the request needs.
    market : MarketContext
    key : str or None
        The curve key the 01 measures bump; every curve if ``None``.
    template : RiskTemplate
        For ``Quote01`` and ``Unexplained01``.
    """

    priced: Priced
    market: object
    key: str | None
    template: RiskTemplate

    @cached_property
    def curve_risk(self) -> PillarRisk:
        """The book's pillar risk with each curve moved on its own; see :func:`by_curve`."""
        return by_curve(self.priced.pillar_risk, self.market)

    @cached_property
    def quote_risk(self) -> QuoteRisk:
        """The book's pillar risk expressed per template quote."""
        return self.template.bind(self.market).quote_risk(self.priced.pillar_risk)


def _pv(request: Request):
    """Measure ``PV``: the value of each position; see :attr:`Priced.value`.

    Every measure takes the :class:`Request` and returns the same pair.

    Returns
    -------
    headers : list of str
        One per column.
    values : ndarray, shape (n_positions, len(headers))
    """
    return ["PV"], request.priced.value.reshape(-1, 1)


def _leg_pv(request: Request):
    """Measure ``LegPV``: present value received and paid, blank where a product has no such leg; see :func:`_pv`."""
    positions = request.priced.book.positions
    values = np.full((len(positions), 2), "", dtype=object)
    for rows, result in request.priced.results:
        leg_pvs = result.get("leg_pvs")
        if leg_pvs is None:
            continue
        cells = ((row, 0 if sign > 0 else 1) for row in rows for _, sign in positions[row].legs)
        for cell, leg_pv in zip(cells, leg_pvs, strict=True):
            values[cell] = float(leg_pv)
    return ["ReceiveLegPV", "PayLegPV"], values


def _dv01(request: Request):
    """Measure ``DV01``: PV change for rates +1bp, on one curve or on all of them; see :func:`_pv`."""
    return ["DV01"], dv01(request.curve_risk, request.market, request.key).reshape(-1, 1)


def _part01(header: str, name: str):
    """``Index01`` or ``Funding01``: the part of ``DV01`` through one ladder, blank if not split; see :func:`_pv`."""

    def measure(request: Request):
        risk = request.priced.risk_through(name)
        values = dv01(by_curve(risk, request.market), request.market, request.key).astype(object)
        values[np.isnan(risk.values).any(axis=1)] = ""
        return [header], values.reshape(-1, 1)

    return measure


def _key_rate(request: Request):
    """Measure ``KeyRate01``: one column per curve pillar; see :func:`_pv`.

    Headed ``KR <date>``, or ``KR <curve> <date>`` when it covers several curves.
    """
    risk = request.curve_risk
    curves = risk.curves if request.key is None else (request.key,)
    headers, ladders = [], []
    for curve in curves:
        dates, ladder = key_ladder(risk, request.market, curve)
        prefix = f"KR {curve}" if len(curves) > 1 else "KR"
        headers.extend(f"{prefix} {d}" for d in np.datetime_as_string(dates, unit="D"))
        ladders.append(ladder)
    return headers, np.hstack(ladders)


def _quote(request: Request):
    """Measure ``Quote01``: one column per template quote, PV change for +1bp on it; see :func:`_pv`."""
    return list(request.quote_risk.labels), request.quote_risk.dv01


def _unexplained(request: Request):
    """Measure ``Unexplained01``: pillar risk the template leaves, summed over pillars; see :func:`_pv`."""
    return ["Unexplained01"], (request.quote_risk.unexplained_sum * BP).reshape(-1, 1)


def _column(header: str, name: str):
    """The measure for one entry of ``PER_POSITION``; see :func:`_pv`."""
    return lambda request: ([header], request.priced.column(name))


# worksheet name, lower case -> (the library measures it is read from, how to lay it out)
MEASURES = {
    "pv": (("pv",), _pv),
    "legpv": (("leg_pvs",), _leg_pv),
    "dv01": (("zero_ladder",), _dv01),
    "index01": (("zero_ladder", "index_ladder"), _part01("Index01", "index_ladder")),
    "funding01": (("zero_ladder", "funding_ladder"), _part01("Funding01", "funding_ladder")),
    "keyrate01": (("zero_ladder",), _key_rate),
    "quote01": (("zero_ladder",), _quote),
    "unexplained01": (("zero_ladder",), _unexplained),
    **{header.lower(): ((name,), _column(header, name)) for header, name in PER_POSITION.items()},
}


def calculate(book: Book, market, names: list[str], key: str | None, template: RiskTemplate) -> np.ndarray:
    """Evaluate a list of measures for a book against a market.

    Parameters
    ----------
    book : Book
    market : MarketContext
    names : list of str
        Measure names, any case; see ``MEASURES``.
    key : str or None
        The curve key the 01 measures bump; every curve if ``None``.
    template : RiskTemplate
        For ``Quote01`` and ``Unexplained01``.

    Returns
    -------
    ndarray of object, shape (n_positions + 1, n_columns)
        Row 0 is the column headers; the measures follow left to right in the order of ``names``.

    Raises
    ------
    ValueError
        If a name is not in ``MEASURES``.
    """
    unknown = [name for name in names if name.strip().lower() not in MEASURES]
    if unknown:
        raise ValueError(f"unknown measure {unknown[0]!r}: use {MEASURE_NAMES}")
    chosen = [MEASURES[name.strip().lower()] for name in names]
    request = Request(book.price(market, {name for library, _ in chosen for name in library}), market, key, template)
    headers: list = []
    blocks: list[np.ndarray] = []
    for _, measure in chosen:
        head, values = measure(request)
        headers.extend(head)
        blocks.append(values)
    table = np.empty((len(book.positions) + 1, len(headers)), dtype=object)
    table[0] = headers
    table[1:] = np.hstack(blocks)
    return table
