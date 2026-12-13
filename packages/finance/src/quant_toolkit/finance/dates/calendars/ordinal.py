"""Ordinal calendar: business-day arithmetic as integer table lookups.

A date is an ordinal, the number of days since 1970-01-01, which is what a ``datetime64[D]`` holds
when viewed as ``int64``.  A calendar is turned into three arrays over a fixed window of ordinals,
once, and every question after that is an index into them:

``good``
    bool, whether each ordinal in the window is a business day.
``bd_days``
    int64, the ordinal of the k-th business day in the window.
``bd_before``
    int64, how many business days lie strictly before each ordinal, which is also the index in
    ``bd_days`` of the first business day on or after it.

With those, counting and advancing need no search::

    o + n bus.days = bd_days[bd_before[roll(o)] + n]

Rolling is a bytemap.  Per convention there is one signed byte per day holding how many days to
move (0 on a business day, +2 to roll a Saturday forward onto Monday, -1 to roll it back to Friday),
with the month rule of the modified conventions already applied when the table is built::

    adjust(o) = o + delta[bdc][o]

A byte per day is 48 KB a convention, small enough to stay in cache, and the gather replaces the
roll, the month comparison and the select.  Tables are built the first time a convention is used.
A roll that would leave the window is stored as ``-128`` and raises on lookup.

A date outside the window, or a roll that would leave it, raises :class:`CalendarRangeError`; it is
never wrapped or clipped.  The default window is the horizon rule-set calendars generate holidays
over.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from quant_toolkit.finance.dates.enums.bd_convention import BDC

_NO_ROLL = np.int8(-128)  # sentinel: the roll would leave the window
_MAX_ROLL = 127  # the largest roll a signed byte holds

DEFAULT_START = np.datetime64("1970-01-01", "D")
DEFAULT_END = np.datetime64("2101-01-01", "D")  # exclusive: the last day is 2100-12-31

_DAY = np.dtype("datetime64[D]")


class CalendarRangeError(ValueError):
    """A date, or the result of rolling or advancing it, falls outside the calendar's window."""


@lru_cache(maxsize=None)
def _month_ids(lo: int, hi: int) -> np.ndarray:
    """Months since 1970-01 of every ordinal in ``[lo, hi)``; independent of any calendar, so shared."""
    ids = np.arange(lo, hi).view(_DAY).astype("datetime64[M]").view(np.int64)
    ids.flags.writeable = False
    return ids


def _unwrap(x):
    """A 0-d array from ``np.where`` back to the scalar a scalar input expects."""
    return x[()] if isinstance(x, np.ndarray) and x.ndim == 0 else x


class OrdinalCalendar:
    """Business-day tables for one calendar over a window of ordinals.

    Parameters
    ----------
    np_calendar : np.busdaycalendar
        The calendar to tabulate.
    start, end : np.datetime64
        The window, ``start`` inclusive and ``end`` exclusive.

    Raises
    ------
    ValueError
        If the window is empty.

    Notes
    -----
    The arrays are read-only, so one instance can be shared by every caller.  Memory is about
    ``8 * (days + business days) + days`` bytes (about 0.7 MB for 1970 to 2100) plus one byte per day
    for each convention used.
    """

    __slots__ = ("lo", "hi", "good", "bd_days", "bd_before", "_deltas")

    def __init__(self, np_calendar: np.busdaycalendar, start: np.datetime64 = DEFAULT_START,
                 end: np.datetime64 = DEFAULT_END):
        self.lo = int(np.datetime64(start, "D").view(np.int64))
        self.hi = int(np.datetime64(end, "D").view(np.int64))
        if self.hi <= self.lo:
            raise ValueError(f"empty calendar window: {start} to {end}")
        days = np.arange(self.lo, self.hi).view(_DAY)
        good = np.is_busday(days, busdaycal=np_calendar)
        self.good = good
        self.bd_days = np.flatnonzero(good) + self.lo
        self.bd_before = np.cumsum(good) - good
        self._deltas: dict[BDC, np.ndarray] = {}
        for table in (self.good, self.bd_days, self.bd_before):
            table.flags.writeable = False

    # -- ordinal interface: int64 ordinals in, int64 ordinals out ---------------------------------------------------

    def _position(self, ordinal):
        """Offsets into the tables, raising for any ordinal outside the window."""
        pos = np.asarray(ordinal) - self.lo
        # one pass: a negative offset becomes a huge unsigned value, so a single max catches both ends
        if pos.size and pos.view(np.uint64).max() >= self.hi - self.lo:
            first, last = np.array([self.lo, self.hi - 1]).view(_DAY)
            got = np.array([np.min(ordinal), np.max(ordinal)]).view(_DAY)
            raise CalendarRangeError(f"date outside the calendar window {first}..{last}; got {got[0]}..{got[1]}")
        return pos

    def _business_day(self, index):
        """The ordinal of the ``index``-th business day, raising when it is not in the window."""
        index = np.asarray(index)
        if index.size and index.view(np.uint64).max() >= self.bd_days.size:
            raise CalendarRangeError("rolling or advancing leaves the calendar window")
        return self.bd_days[index]

    def is_good(self, ordinal):
        """Whether each ordinal is a business day."""
        return self.good[self._position(ordinal)]

    def _delta(self, bdc: BDC) -> np.ndarray:
        """The signed-byte roll distance for every ordinal in the window under ``bdc``; built on first use."""
        table = self._deltas.get(bdc)
        if table is None:
            table = self._deltas[bdc] = self._build_delta(bdc)
        return table

    def _build_delta(self, bdc: BDC) -> np.ndarray:
        ordinals = np.arange(self.lo, self.hi)
        n_bd = self.bd_days.size
        ahead = self.bd_before  # index of the first business day on or after
        behind = ahead - ~self.good  # index of the last business day on or before
        ahead_ok, behind_ok = ahead < n_bd, behind >= 0
        forward = np.where(ahead_ok, self.bd_days[np.minimum(ahead, n_bd - 1)] - ordinals, 0)
        backward = np.where(behind_ok, self.bd_days[np.maximum(behind, 0)] - ordinals, 0)
        months = _month_ids(self.lo, self.hi)
        if bdc is BDC.Following:
            delta, ok = forward, ahead_ok
        elif bdc is BDC.Preceding:
            delta, ok = backward, behind_ok
        elif bdc is BDC.ModifiedFollowing:  # forward unless that leaves the month, then back
            stays = months[np.where(ahead_ok, ordinals + forward - self.lo, 0)] == months
            delta, ok = np.where(stays, forward, backward), ahead_ok & (stays | behind_ok)
        else:  # ModifiedPreceding: back unless that leaves the month, then forward
            stays = months[np.where(behind_ok, ordinals + backward - self.lo, 0)] == months
            delta, ok = np.where(stays, backward, forward), behind_ok & (stays | ahead_ok)
        ok = ok | self.good  # a business day never rolls, so it is valid wherever its neighbours are not
        delta = np.where(self.good, 0, delta)
        if np.abs(delta[ok]).max(initial=0) > _MAX_ROLL:
            raise ValueError(f"calendar has a gap of more than {_MAX_ROLL} days between business days")
        table = np.where(ok, delta, _NO_ROLL).astype(np.int8)
        table.flags.writeable = False
        return table

    def adjust(self, ordinal, bdc: BDC):
        """Roll each ordinal onto a business day under ``bdc``; a business day is unchanged."""
        if bdc is BDC.NoAdjustment:
            return ordinal
        delta = self._delta(bdc)[self._position(ordinal)]
        if delta.size and delta.min() == _NO_ROLL:
            raise CalendarRangeError("rolling leaves the calendar window")
        return ordinal + delta

    def add_business_days(self, ordinal, days: int, bdc: BDC):
        """Roll under ``bdc``, then move ``days`` business days; ``NoAdjustment`` moves calendar days."""
        if bdc is BDC.NoAdjustment:
            return ordinal + days
        rolled = self.adjust(ordinal, bdc)  # a business day inside the window, so its offset needs no check
        return self._business_day(self.bd_before[rolled - self.lo] + days)

    # -- datetime64[D] interface -----------------------------------------------------------------------------------

    @staticmethod
    def _ordinals(dt):
        if dt.dtype != _DAY:
            raise TypeError(f"expected datetime64[D], got {dt.dtype}")
        return dt.view(np.int64)

    def is_good_bd(self, dt):
        """:meth:`is_good` for ``datetime64[D]``."""
        return self.is_good(self._ordinals(dt))

    def adjust_date(self, dt, bdc: BDC):
        """:meth:`adjust` for ``datetime64[D]``."""
        return self.adjust(self._ordinals(dt), bdc).view(_DAY)

    def add_bdays(self, dt, days: int, bdc: BDC):
        """:meth:`add_business_days` for ``datetime64[D]``."""
        return self.add_business_days(self._ordinals(dt), days, bdc).view(_DAY)
