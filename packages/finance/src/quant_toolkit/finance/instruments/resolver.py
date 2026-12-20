"""Resolve trader terms into dates and curve keys."""

from __future__ import annotations

from quant_toolkit.finance.conventions import ConventionRegistry, CurveKey, RateIndex, default_registry
from quant_toolkit.finance.dates import BDC, Date, Term, add_business_days, add_term
from quant_toolkit.finance.dates.term import TermType

STDCSA = "STDCSA"
"""The default funding id: the market-standard (cleared / standard CSA) discount curve."""


def resolve_index(
    rate_index: str | CurveKey,
    currency: str | None = None,
    index_tenor: str | Term | None = None,
    registry: ConventionRegistry = default_registry,
) -> tuple[CurveKey, RateIndex]:
    """Resolve a full projection key or a family with an optional published tenor."""
    if isinstance(rate_index, str) and "." not in rate_index:
        family = registry.family(CurveKey(currency if currency is not None else "USD", rate_index))
        index = family.index(index_tenor)
        return CurveKey.projection(family.currency, family.name, index.tenor), index
    key = CurveKey.parse(rate_index)
    if currency is not None and currency.strip().upper() != key.currency:
        raise ValueError(f"{key} does not match currency {currency}")
    if index_tenor is not None and key != CurveKey.projection(key.currency, key.name, index_tenor):
        raise ValueError(f"{key} does not match index_tenor {index_tenor}")
    return key, registry.index(key)


def curve_name(currency: str, index_name: str | CurveKey) -> str:
    """The projection curve key an instrument in ``currency`` names, normalised: ``'USD.SOFR.1D'``.

    ``index_name`` is the full key (``CCY.INDEX.TENOR``); it must be a projection key in the
    instrument's currency.

    Raises
    ------
    ValueError
        If it is not a projection key, or names another currency.
    """
    key = CurveKey.parse(index_name)
    if key.is_discount:
        raise ValueError(f"index {index_name!r} is a discount key; a floating leg projects off 'CCY.INDEX.TENOR'")
    if key.currency != currency.strip().upper():
        raise ValueError(f"index {index_name!r} names currency {key.currency} but the instrument is in {currency}")
    return str(key)


def funding_curve_name(currency: str, funding_id: str = STDCSA) -> str:
    """Discount curve key: literally ``CCY.FUNDING_ID``, e.g. ``('USD', 'STDCSA') -> 'USD.STDCSA'``.

    A funding id is one slot (``STDCSA``, ``UST``, ``USDSTDCSA``); nothing resets off a
    discount curve, so a tenor is rejected.
    """
    if "." in funding_id:
        raise ValueError(
            f"funding id {funding_id!r} must be one slot (a discount curve has no tenor); "
            "register the index curve under the discount key instead"
        )
    return str(CurveKey.discount(currency, funding_id))


def roll_spot(as_of: Date, spot_lag: Term, calendar: str) -> Date:
    """Spot/effective date = ``as_of`` advanced by the spot lag to a good business day.

    Business-day lags go through the calendar-aware path; calendar-tenor lags add the term
    then adjust Following.  A zero lag is a no-op.
    """
    if spot_lag.term_length == 0:
        return as_of
    if spot_lag.term_type == TermType.BusinessDays:
        eff = add_business_days(as_of.to_numpy(), spot_lag.term_length, BDC.Following, calendar)
    else:
        eff = add_term(as_of.to_numpy(), spot_lag, BDC.Following, calendar)
    return Date.from_numpy(eff)


def resolve_effective(effective: Date | Term | None, as_of: Date | None, spot_lag: Term, calendar: str) -> Date:
    """The effective date from what the trader gave: a ``Date`` as is, a ``Term`` offset from
    ``as_of`` (``Term.from_str("2BD")``), or ``None`` for the convention's spot date.

    A term is rolled Following on ``calendar``.  ``as_of`` is only read when ``effective`` is
    not a ``Date`` and defaults to today.
    """
    if isinstance(effective, Date):
        return effective
    start = as_of if as_of is not None else Date.today()
    return roll_spot(start, spot_lag if effective is None else effective, calendar)
