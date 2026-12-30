"""Pricer and Program protocols — the interface every product pricer satisfies.

A *pricer* is the impure prep step: it takes instruments, builds schedules, resolves curve names and
lowers the lot into a *program*.  A *program* is the compiled, repriceable artifact: ``reprice(market)``
is the cheap repeatable step and must not rebuild anything.  Both are structural (``Protocol``): the
three pricers (``LegPricer``, ``FuturesPricer``, ``SwaptionPricer``) satisfy ``Pricer`` without
inheriting from it, and a Treasury future or option pricer only has to match the shape.

What a pricer pins down
-----------------------
- ``default_backend``: the engine it binds (see ``docs/engine_selection.md``); every ``compile`` /
  ``price`` takes ``backend=None`` meaning that default.
- ``compile(instruments, *, backend=None, gradient_backend=None) -> Program``: compile once.
- ``price(instruments, market, *, backend=None) -> result``: compile and reprice in one call.

What a program pins down
------------------------
- ``measures``: the request names the program answers (``"pv"``, ``"cashflows"``, ``"greeks"`` ...).
- ``n_positions``: how many instruments it holds; every per-position array has this leading length.
- ``price(market, requests=None) -> result``: the product's result type (``PricingResult`` for leg
  products, ``FuturesPricingResult``, ``SwaptionPricingResult``).  Results differ per product on
  purpose, but each exposes ``value``, the one number per position that risk differentiates.
  ``requests`` names the measures wanted; ``None`` is the base set (the result's own fields).
  Graph measures share their dependencies within a run and compute only when requested.
  Keyword ``settings`` steer the measures that need a choice
  (``curve="USD.STDCSA"`` for ``dv01``); an unknown setting is a ``TypeError``.  ``template=`` (a
  ``RiskTemplate``, bound or not) re-expresses the risk measures as risk to the template's quotes:
  the ladders come back as ``QuoteRisk`` (unexplained pillar risk included) and ``dv01`` as the sum
  over the template's quotes on the curve.  Measures that are not risk are unchanged.
  ``gamma_1bp`` / ``gamma_ladder`` are parallel curve gamma, by differencing the exact gradient;
  ``gamma_step=`` sets the bump.  With a template they are in quote space with the template frozen
  as bound; ``rebind_template=True`` rebinds it at each bumped market.  Requests are lenient so one
  list can be sent to a mixed book: a measure this product does not answer is skipped and reads back
  as ``None`` from ``result.get(name)``.  Only a name no product answers raises (a typo).
- ``pillar_gradient(market) -> PillarGradient``: ``d value / d z`` over every curve parameter, from
  the selected gradient engine.  This is what ``pillar_risk`` and ``RiskEngine`` consume, so neither names a
  concrete program.

``reprice`` is not part of this protocol: it is the engine-level primitive (``PricingProgram.reprice``
and the engine programs return the raw ``KernelResult``).

Callers outside this package do not name a concrete pricer: ``pricer_registry`` maps an instrument
class to its pricer class, and ``compile_instruments`` (in ``instruments.priceable``) is the lookup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Protocol, Sequence, TypeVar, runtime_checkable

import numpy as np

from quant_toolkit.finance.pricing.types import Backend

InstrumentT_contra = TypeVar("InstrumentT_contra", contravariant=True)
ProgramT_co = TypeVar("ProgramT_co", covariant=True)
ResultT_co = TypeVar("ResultT_co", covariant=True)


@dataclass(frozen=True)
class PillarGradient:
    """A program's first-order curve risk at one market.

    Parameters
    ----------
    layout : ParamLayout
        The parameter blocks ``values`` is laid out over.
    values : ndarray of float64, shape (n_positions, n_params)
        ``d value / d z`` per unit of zero rate.
    value : ndarray of float64, shape (n_positions,)
        The differentiated value at the same market.
    """

    layout: Any
    values: np.ndarray
    value: np.ndarray
    backend: Backend | None = None
    method: str | None = None


_known_measures: set[str] = set()


def declare_measures(names: Iterable[str]) -> frozenset[str]:
    """Publish a program's measure names into the shared vocabulary and return them frozen."""
    measures = frozenset(names)
    _known_measures.update(measures)
    return measures


def known_measures() -> frozenset[str]:
    """Every measure some program answers."""
    return frozenset(_known_measures)


# Settings a ``price`` call may pass through to its measures.
KNOWN_SETTINGS = frozenset({"curve", "template", "gamma_step", "rebind_template"})


def resolve_requests(
    requests: Iterable[str] | None, measures: frozenset[str], default: Iterable[str], settings: dict | None = None
) -> frozenset[str]:
    """The requested measures this program answers.

    Parameters
    ----------
    requests : iterable of str or None
        ``None`` means ``default``.
    measures : frozenset of str
        What the program answers.
    default : iterable of str
        The fields returned by default.
    settings : dict, optional
        Optional risk settings for the graph.

    Returns
    -------
    frozenset of str
        ``requests`` restricted to ``measures``; the rest read back as ``None`` from the result.

    Raises
    ------
    ValueError
        If a request is a name no program answers.
    TypeError
        If the request uses an unknown pricing setting.
    """
    if settings and (unknown_settings := settings.keys() - KNOWN_SETTINGS):
        raise TypeError(
            f"unknown pricing setting(s) {sorted(unknown_settings)}; known: {', '.join(sorted(KNOWN_SETTINGS))}"
        )
    if requests is None:
        return frozenset(default)
    asked = frozenset((requests,) if isinstance(requests, str) else requests)
    unknown = asked - _known_measures
    if unknown:
        raise ValueError(f"unknown pricing request(s) {sorted(unknown)}; known: {', '.join(sorted(_known_measures))}")
    return asked & measures


@runtime_checkable
class Program(Protocol):
    """A compiled book: price it against any market without rebuilding."""

    measures: frozenset[str]

    @property
    def n_positions(self) -> int: ...

    def price(self, market: Any, requests: Sequence[str] | None = None, **settings: Any) -> Any: ...

    def pillar_gradient(self, market: Any, *, backend: Backend | None = None) -> PillarGradient: ...


@runtime_checkable
class Pricer(Protocol[InstrumentT_contra, ProgramT_co, ResultT_co]):
    """Compiles instruments into a :class:`Program` and prices them against a market."""

    default_backend: Backend

    def compile(
        self,
        instruments: Sequence[InstrumentT_contra],
        *,
        backend: Backend | None = None,
        gradient_backend: Backend | None = None,
    ) -> ProgramT_co: ...

    def price(
        self, instruments: Sequence[InstrumentT_contra], market: Any, *, backend: Backend | None = None
    ) -> ResultT_co: ...
