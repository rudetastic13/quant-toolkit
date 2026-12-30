"""MarketContext — the curves a market knows, by key, plus vols, fixings and conventions.

A market is a ``Mapping[str, YieldCurve]``: ``market["USD.SOFR.1D"]`` is the curve registered
under that key (origin = ``as_of``, the key's index family, the key's fixings) and
``market[key].zero_curve`` the mathematical object underneath, which is what composites,
ownership and the engines' parameter layout work on.  Keys follow the grammar of
:class:`quant_toolkit.finance.conventions.CurveKey`: ``CCY.INDEX.TENOR`` projects, ``CCY.NAME`` discounts.
The curves live in one :class:`~quant_toolkit.finance.markets.yield_curve_group.YieldCurveGroup` per currency;
a key is resolved by its currency.

Assembly is by ``add`` and reads like finance::

    market = MarketContext(as_of)
    market.add(sofr, funding_names=["USD.STDCSA"])    # projects as USD.SOFR.1D, discounts as USD.STDCSA
    market.add(fedfund)                               # key USD.FEDFUND.1D, built as sofr - 5 * bp

``market["USD.STDCSA"] = sofr`` is the same registration one key at a time (``add`` under that
name alone; a bare ``DiscountCurve`` is wrapped, a ``YieldCurve`` under another key is re-keyed).
Sharing is by object identity, declared by construction: writing ``sofr.zero_curve - 5 * bp``
already says the Fed Funds curve is built on SOFR.  Scenarios propagate through that
structure: ``with_curve`` and ``bump`` return new markets in which the moved object is replaced
wherever it appears, so "bump SOFR" moves Fed Funds and leaves the basis alone.  A registered
key owns the parameters nobody else owns (:meth:`MarketContext.leaf_owner`); ``bump(key, ...)``
moves exactly those.  Ownership is market-wide: a curve in one currency's group may be built on
an atom registered in another's.

Projection and par-rate logic deliberately lives in
:class:`quant_toolkit.finance.markets.rate_generator.RateGenerator`, not here.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from quant_toolkit.finance.conventions import ConventionRegistry, CurveKey, default_registry
from quant_toolkit.finance.dates import Date
from quant_toolkit.finance.markets import diagnostics, scenarios
from quant_toolkit.finance.markets.ownership import CurveOwnership, contains_curve, resolve_ownership
from quant_toolkit.finance.markets.curves import DiscountCurve, YieldCurve
from quant_toolkit.finance.markets.fixings import HistoricalFixings
from quant_toolkit.finance.markets.yield_curve_group import YieldCurveGroup

FloatArray = np.ndarray


class MarketContext(Mapping[str, YieldCurve]):
    """Registered curves by key, with the as-of date, conventions, fixings and vols pricers read.

    Parameters
    ----------
    as_of : Date
        Valuation date; the origin of every registered curve.
    curves : Mapping[str, DiscountCurve or YieldCurve], optional
        Initial registrations, applied in order through :meth:`__setitem__`.
    conventions : ConventionRegistry, optional
        Where projection keys look their index family up.  Default: the library registry.
    vols : VolNamespace or None, optional

    Notes
    -----
    A market is mutable while it is being assembled and :meth:`freeze` makes it read-only.
    :meth:`with_curve`, :meth:`bump` and :meth:`with_fixings` return frozen copies; the market
    they were called on is never changed.  ``market[key]`` is the registered ``YieldCurve``,
    one per key; ``market[key].zero_curve`` is the mathematical curve it holds.

    Examples
    --------
    >>> market = MarketContext(Date(2026, 6, 1))                              # doctest: +SKIP
    >>> market.add(sofr, funding_names=["USD.STDCSA"])                        # doctest: +SKIP
    >>> market["USD.FEDFUND.1D"] = market["USD.SOFR.1D"].zero_curve - 5 * bp  # doctest: +SKIP
    >>> market.leaf_owner()                                                   # doctest: +SKIP
    {<id of sofr>: 'USD.SOFR.1D', <id of the spread>: 'USD.FEDFUND.1D'}
    >>> up = market.bump("USD.SOFR.1D", 1e-4)      # Fed Funds follows, the spread does not  # doctest: +SKIP
    """

    __slots__ = ("_as_of", "_origin", "_groups", "_conventions", "_vols", "_frozen", "_flat", "_ownership")

    def __init__(
        self,
        as_of: Date,
        curves: Mapping[str, DiscountCurve | YieldCurve] | None = None,
        *,
        conventions: ConventionRegistry = default_registry,
        vols: Any | None = None,
    ) -> None:
        self._as_of = as_of
        self._origin = np.datetime64(as_of.to_numpy(), "D")
        self._groups: dict[str, YieldCurveGroup] = {}
        self._conventions = conventions
        self._vols = vols
        self._frozen = False
        self._flat: dict[str, YieldCurve] | None = None
        self._ownership: CurveOwnership | None = None
        if curves:
            for key, curve in curves.items():
                self[key] = curve

    # -- identity -------------------------------------------------------------------------

    @property
    def as_of(self) -> Date:
        """Valuation date; the origin of every registered curve."""
        return self._as_of

    @property
    def origin(self) -> np.datetime64:
        """:attr:`as_of` as ``datetime64[D]``."""
        return self._origin

    @property
    def conventions(self) -> ConventionRegistry:
        return self._conventions

    @property
    def vols(self) -> Any | None:
        return self._vols

    @property
    def fixings(self) -> Mapping[str, HistoricalFixings]:
        """Historical prints by curve key, read off the registered views (read-only)."""
        return MappingProxyType(
            {
                name: view.historical_fixings
                for name, view in self._views().items()
                if view.historical_fixings is not None
            }
        )

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def groups(self) -> Mapping[str, YieldCurveGroup]:
        """The per-currency groups, by ISO code, in registration order."""
        return MappingProxyType(self._groups)

    def group(self, currency: str) -> YieldCurveGroup:
        """The group holding ``currency``'s curves.

        Raises
        ------
        KeyError
            If no curve in that currency is registered.
        """
        try:
            return self._groups[str(currency).strip().upper()]
        except KeyError:
            raise KeyError(f"no {currency} curves registered") from None

    @staticmethod
    def _key(key: CurveKey | str) -> str:
        return str(CurveKey.parse(key))

    def _views(self) -> dict[str, YieldCurve]:
        """Every registered view by name: group order, then registration order within a group."""
        if self._flat is not None:
            return self._flat
        views = {name: view for group in self._groups.values() for name, view in group.items()}
        if self._frozen:
            self._flat = views
        return views

    def _view(self, key: CurveKey | str) -> YieldCurve:
        if self._frozen and isinstance(key, str):
            view = self._views().get(key)
            if view is not None:
                return view
        parsed = CurveKey.parse(key)
        group = self._groups.get(parsed.currency)
        if group is not None:
            try:
                return group[str(parsed)]
            except KeyError:
                pass
        raise KeyError(f"no curve registered under '{key}'")

    def _owners(self) -> CurveOwnership:
        """Resolve once per frozen market. During assembly groups can still change."""
        if self._ownership is not None:
            return self._ownership
        ownership = resolve_ownership(self._views())
        if self._frozen:
            self._ownership = ownership
        return ownership

    # -- Mapping ----------------------------------------------------------------------------

    def __getitem__(self, key: str) -> YieldCurve:
        return self._view(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._views())

    def __len__(self) -> int:
        return sum(len(group) for group in self._groups.values())

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, (str, CurveKey)):
            return False
        try:
            self._view(key)
        except (KeyError, ValueError):
            return False
        return True

    # -- assembly -------------------------------------------------------------------------

    def _as_view(self, name: str, curve: DiscountCurve | YieldCurve) -> YieldCurve:
        """``curve`` as the view registered under ``name``: a ``YieldCurve`` under another key is
        re-keyed without its fixings (they belong to the index it was built for, not to an alias)."""
        if isinstance(curve, YieldCurve):
            if curve.name == name:
                return curve
            return YieldCurve.from_registry(curve.origin, curve.zero_curve, key=name, registry=self._conventions)
        if isinstance(curve, DiscountCurve):
            return YieldCurve.from_registry(self._origin, curve, key=name, registry=self._conventions)
        raise TypeError(f"'{name}': expected a DiscountCurve or YieldCurve, got {type(curve).__name__}")

    def add(self, yield_curve: YieldCurve, *, funding_names: Iterable[CurveKey | str] = ()) -> None:
        """Register ``yield_curve`` under its key and under each of ``funding_names`` (assembly).

        Parameters
        ----------
        yield_curve : YieldCurve
            Must have this market's origin; its key's family and tenor must be in ``conventions``.
        funding_names : iterable of str or CurveKey, optional
            Discount keys in the same currency the curve also discounts under (``"USD.STDCSA"``).

        Raises
        ------
        TypeError
            If the market is frozen, or ``yield_curve`` is not a ``YieldCurve``.
        ValueError
            If the origin differs, if a key already registered would be redefined in terms of the
            curve it replaces (that is a redefinition, not a scenario: build the new curve from
            the atoms), or if the registration makes a leaf's ownership ambiguous (see
            :meth:`leaf_owner`); the market is left as it was.
        """
        if self._frozen:
            raise TypeError("this MarketContext is frozen; use with_curve() / bump() for scenario copies")
        if not isinstance(yield_curve, YieldCurve):
            raise TypeError(f"expected a YieldCurve, got {type(yield_curve).__name__}")
        if yield_curve.origin != self._origin:
            raise ValueError(
                f"'{yield_curve.name}': YieldCurve origin {yield_curve.origin} is not the market's as_of {self._origin}"
            )
        name = self._conventions.validate(yield_curve.key)
        group = self._groups.get(name.currency)
        previous = group.get(str(name)) if group is not None else None
        if (
            previous is not None
            and previous.zero_curve is not yield_curve.zero_curve
            and contains_curve(yield_curve.zero_curve, previous.zero_curve)
        ):
            raise ValueError(
                f"'{name}' would be redefined in terms of the curve it replaces; assign a curve built from "
                "the atoms, or use with_curve() / bump() to move it"
            )
        new_currency = group is None
        if new_currency:
            group = YieldCurveGroup(name.currency)
        before = dict(group._views)
        group.add(yield_curve, funding_names=funding_names)
        self._groups[name.currency] = group
        try:
            self._owners()
        except ValueError:
            if new_currency:
                del self._groups[name.currency]
            else:
                group._views = before
            raise

    def __setitem__(self, key: str, curve: DiscountCurve | YieldCurve) -> None:
        """Register ``curve`` under ``key``: :meth:`add` under that one name.

        Parameters
        ----------
        key : str
            ``CCY.INDEX.TENOR`` (its family and tenor must be in ``conventions``) or ``CCY.NAME``.
        curve : DiscountCurve or YieldCurve
            A ``YieldCurve`` must have this market's origin; under its own key its fixings come
            along, under another key they do not.
        """
        if self._frozen:
            raise TypeError("this MarketContext is frozen; use with_curve() / bump() for scenario copies")
        self.add(self._as_view(self._key(key), curve))

    # -- ownership ----------------------------------------------------------------------

    def leaf_owner(self) -> dict[int, str]:
        """Which registered key owns each atom: ``{id(atom): key}``.

        An atom reached by several keys belongs to the one reaching it by the shortest path
        (its own key when it is registered directly); at equal depth a projection key beats a
        discount key, and among registered objects the first registered wins.

        Raises
        ------
        ValueError
            When distinct curves of the same kind reach an unregistered atom at the same depth.
            Aliases of one composite share its owner, just like aliases of a standalone atom.
        """
        return self._owners().leaves.copy()

    def owned(self, key: str) -> tuple[DiscountCurve, ...]:
        """The atoms ``key`` owns, in the parameter order of ``market[key].zero_curve``.

        ``bump(key, vector)`` lays ``vector`` out over their parameters in this order.
        """
        return self._owners().blocks[self._view(key).name]

    # -- scenarios ----------------------------------------------------------------------

    def _copy(self, views: dict[str, YieldCurve]) -> MarketContext:
        """A frozen market holding ``views``, grouped by currency; group settings carry over."""
        out = MarketContext.__new__(MarketContext)
        out._as_of = self._as_of
        out._origin = self._origin
        out._conventions = self._conventions
        out._vols = self._vols
        out._frozen = True
        # Replacements keep group order. An insertion may belong to an earlier currency.
        out._flat = views if len(views) == len(self) else None
        out._ownership = None
        by_currency: dict[str, dict[str, YieldCurve]] = {ccy: {} for ccy in self._groups}
        for name, view in views.items():
            by_currency.setdefault(view.key.currency, {})[name] = view
        out._groups = {
            ccy: (self._groups[ccy] if ccy in self._groups else YieldCurveGroup(ccy))._rebound(group_views)
            for ccy, group_views in by_currency.items()
        }
        return out

    def curve_owner(self, key: str | CurveKey) -> str:
        """Resolve a curve alias to its projection key or first registered discount key.

        This identifies the whole curve. A composite can also contain atoms owned
        by other keys, which are resolved separately by leaf_owner.
        """
        return self._owners().roots[id(self._view(key).zero_curve)]

    def with_curve(self, key: str | YieldCurve, curve: DiscountCurve | YieldCurve | None = None) -> MarketContext:
        """A frozen copy in which ``key`` holds ``curve``.

        ``with_curve(yield_curve)`` alone registers it under its own key.

        When ``key`` owns the object it held (a projection key over a discount key, then the
        first registered), that object *moved*: every other key holding it follows, and every
        composite built on it is rebuilt on ``curve``.
        When ``key`` is an alias (``USD.STDCSA`` on the SOFR object) or new, only ``key`` changes.
        Fixings under ``key`` are replaced only when ``curve`` is a ``YieldCurve`` carrying some.

        Raises
        ------
        ValueError
            If ``curve`` is built on the curve ``key`` holds: that is a redefinition, which is an
            assembly step (``market[key] = ...``), not a scenario.
        """
        if curve is None:
            if not isinstance(key, YieldCurve):
                raise TypeError("with_curve(key, curve), or with_curve(yield_curve) to use the curve's own key")
            key, curve = key.name, key
        name = self._key(key)
        view = self._as_view(name, curve)
        if view.origin != self._origin:
            raise ValueError(f"'{name}': YieldCurve origin {view.origin} is not the market's as_of {self._origin}")
        self._conventions.validate(name)
        views = self._views()
        move = name in views and self.curve_owner(name) == name
        return self._copy(scenarios.with_curve(views, view, move_aliases=move))

    def with_fixings(self, key: str, fixings: HistoricalFixings | None) -> MarketContext:
        """A frozen copy with ``key``'s historical prints replaced (``None`` removes them)."""
        name = self._key(key)
        views = self._views().copy()
        if name not in views:
            raise KeyError(f"no curve registered under '{key}'")
        views[name] = views[name].with_historical_fixings(fixings)
        return self._copy(views)

    def with_atom_params(self, updates: Iterable[tuple[DiscountCurve, FloatArray]]) -> MarketContext:
        """Apply several parameter blocks in one frozen copy of the market.

        Pass each atom from this market once, paired with its parameter vector.
        Resolve ownership before a series of scenarios. Each scenario rebuilds
        shared curves once, including composites used as the base of another curve.
        """
        return self._copy(scenarios.with_atom_params(self._views(), updates))

    def with_params(self, key: str, params: FloatArray) -> MarketContext:
        """A frozen copy with the parameters ``key`` owns replaced by ``params``.

        Parameters
        ----------
        key : str
        params : array_like of float64
            Laid out over :meth:`owned` in parameter order; this is what a calibrator writes.

        Returns
        -------
        MarketContext
            The re-parameterised atoms are replaced wherever they appear.

        Raises
        ------
        ValueError
            If ``key`` owns no parameters, or ``params`` has the wrong length.
        """
        name = self._key(key)
        updates = scenarios.parameter_updates(name, self.owned(name), params, bump=False)
        return self.with_atom_params(updates)

    def bump(self, key: str, amount: float | FloatArray) -> MarketContext:
        """A frozen copy with the parameters ``key`` owns shifted by ``amount``.

        Parameters
        ----------
        key : str
        amount : float or array_like of float64
            A scalar moves every owned parameter by it; a vector is laid out over
            :meth:`owned` in parameter order (one entry per pillar zero rate, or per spread).

        Returns
        -------
        MarketContext
            The moved atoms are replaced wherever they appear, so every curve built on them
            follows and nothing else changes.

        Raises
        ------
        ValueError
            If ``key`` owns no parameters, or a vector has the wrong length.
        """
        name = self._key(key)
        updates = scenarios.parameter_updates(name, self.owned(name), amount, bump=True)
        return self.with_atom_params(updates)

    def freeze(self) -> MarketContext:
        """Make this market read-only (in place) and return it."""
        if not self._frozen:
            for group in self._groups.values():
                group._freeze()
            self._frozen = True
        return self

    # -- diagnostics ----------------------------------------------------------------------

    def to_mermaid(self) -> str:
        """The registered curves as a Mermaid flowchart.

        Registered keys are boxes; an alias key points (dotted) at the key owning its object;
        a composite points at its components with the component label and weight on the edge;
        unregistered curves are rounded nodes labelled by the component label that reaches them.
        """
        return diagnostics.to_mermaid(self._views(), self._owners().roots)

    def __repr__(self) -> str:
        state = "frozen" if self._frozen else "mutable"
        return f"MarketContext(as_of={self._as_of}, curves={list(self)!r}, {state})"
