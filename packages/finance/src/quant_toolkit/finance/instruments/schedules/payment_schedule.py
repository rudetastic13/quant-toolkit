"""PaymentSchedule: numpy array container built from generate_schedule()."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from quant_toolkit.finance.dates import (
    Date,
    Term,
    Frequency,
    DayCountMethod,
    BDC,
    Roll,
    Direction,
    np_date_based_utils_module,
    period_fractions,
)
from quant_toolkit.finance.dates.enums import FixingType
from quant_toolkit.finance.dates.schedules import generate_schedule
from quant_toolkit.finance.instruments.schedules.observation import (
    LookbackStyle,
    ObservationSchedule,
    build_observation_grid,
)

_dt_utils = np_date_based_utils_module()


def adjust_schedule_boundaries(
    boundaries: np.ndarray,
    bdc: BDC,
    calendar: str,
    *,
    protected: set | None = None,
    adjust_endpoints: bool = True,
) -> np.ndarray:
    """Roll schedule boundary dates to good business days under ``bdc``.

    Every boundary is BDC-adjusted.  When ``adjust_endpoints`` is False, any boundary that
    matches a user-supplied explicit date in ``protected`` (effective / maturity /
    first-regular / last-regular) is restored to its raw value, so a contractual odd-day
    endpoint can flow through unadjusted.  ``BDC.NoAdjustment`` is a no-op.

    Adjustment is idempotent (re-adjusting a good business day returns it unchanged), so
    downstream payment-date adjustment is safe to apply on top.
    """
    if bdc is BDC.NoAdjustment:
        return boundaries.copy()
    adjusted = _dt_utils.adjust_date(boundaries.copy(), bdc, calendar)
    if not adjust_endpoints and protected:
        prot = np.array(sorted(protected), dtype="datetime64[D]")
        keep = np.isin(boundaries, prot)
        adjusted[keep] = boundaries[keep]
    return adjusted


@dataclass
class PaymentSchedule:
    """Numpy array container for a single leg's accrual/payment grid.

    Built once from ``build_payment_schedule``.  Notional is contract data on the leg, not
    part of the date grid. Treat arrays as read-only. Unchanged payment dates
    can share storage with the accrual grid.
    """

    accrual_starts: np.ndarray       # datetime64[D], N periods
    accrual_ends: np.ndarray         # datetime64[D], N periods
    payment_dates: np.ndarray        # datetime64[D], N periods (BDC-adjusted + delay)
    period_fracs: np.ndarray         # float64, N periods
    is_stub: NDArray[np.bool_]      # N explicit stub flags, aligned after collapsed periods are removed

    @property
    def n_periods(self) -> int:
        return len(self.accrual_starts)


def _single_fixing_windows(
    reset_boundaries: np.ndarray,
    accrual_starts: np.ndarray,
    fixing_type: FixingType,
    bdc: BDC,
    calendar: str,
    reset_frequency: Frequency,
) -> tuple[np.ndarray, np.ndarray]:
    """Map each accrual period to its governing single-fixing reset window.

    Windows are the consecutive ``[reset_boundaries[j-1], reset_boundaries[j]]`` spans,
    prepended with one synthetic pre-effective window (one reset term back, BDC-adjusted on
    the reset calendar) so an in-advance first period has something to read.

    - ``Arrears``: the window *containing* the accrual start — for aligned frequencies this
      is the accrual window itself; for a slower reset it is the enclosing super-period.
    - ``Advance``: the window *ending* on/before the accrual start — the previous span, the
      synthetic pre-effective window for the first period(s).

    A slower ``reset_frequency`` (e.g. pay Monthly / reset Annually) naturally maps several
    consecutive accrual periods to the same repeated window; downstream projection dedups
    repeated dates.
    """
    try:
        pre = _dt_utils.add_term(
            reset_boundaries[:1].copy(), -Term.from_frequency(reset_frequency), bdc, calendar
        )
    except KeyError:  # Frequency.Once has no Term equivalent — mirror the first span
        span = reset_boundaries[1] - reset_boundaries[0] if reset_boundaries.shape[0] > 1 else np.timedelta64(1, "D")
        pre = _dt_utils.adjust_date(reset_boundaries[:1] - span, bdc, calendar)
    win_starts = np.concatenate([pre, reset_boundaries[:-1]])
    win_ends = reset_boundaries
    k = np.searchsorted(reset_boundaries, accrual_starts, side="right")
    if fixing_type == FixingType.Advance:
        k = k - 1
    k = np.clip(k, 0, len(win_ends) - 1)
    return win_starts[k], win_ends[k]


def resolve_direction(direction: Direction | None, first: Date | None, last: Date | None) -> Direction:
    """Anchor on the first regular date only when it is the sole explicit regular boundary."""
    if direction is not None:
        return direction
    return Direction.Forward if first is not None and last is None else Direction.Backward


def build_payment_schedule(
    effective: Date,
    maturity: Date,
    frequency: Frequency,
    day_count_method: DayCountMethod,
    bdc: BDC,
    calendar: str,
    roll: Roll = Roll.Empty,
    direction: Direction | None = None,
    payment_delay: Term | None = None,
    first_regular: Date | None = None,
    last_regular: Date | None = None,
    *,
    adjust_endpoints: bool = True,
    payment_calendar: str | None = None,
    bdc_pay: BDC | None = None,
) -> PaymentSchedule:
    """Build only the accrual and settlement arrays, without fixing windows."""
    payment, _ = build_leg_schedules(
        effective,
        maturity,
        frequency,
        day_count_method,
        bdc,
        calendar,
        roll=roll,
        direction=direction,
        payment_delay=payment_delay,
        first_regular=first_regular,
        last_regular=last_regular,
        adjust_endpoints=adjust_endpoints,
        payment_calendar=payment_calendar,
        bdc_pay=bdc_pay,
        build_observations=False,
    )
    return payment


def build_leg_schedules(
    effective: Date,
    maturity: Date,
    frequency: Frequency,
    day_count_method: DayCountMethod,
    bdc: BDC,
    calendar: str,
    roll: Roll = Roll.Empty,
    direction: Direction | None = None,
    payment_delay: Term | None = None,
    first_regular: Date | None = None,
    last_regular: Date | None = None,
    reset_frequency: Frequency | None = None,
    fixing_type: FixingType = FixingType.Arrears,
    adjust_endpoints: bool = True,
    build_observations: bool = True,
    observation_calendar: str | None = None,
    rate_lookback: int = 0,
    rate_lockout: int = 0,
    lookback_style: LookbackStyle | None = None,  # None: Lookback on a daily grid, ObservationShift on a term grid
    *,
    payment_calendar: str | None = None,
    bdc_pay: BDC | None = None,
) -> tuple[PaymentSchedule, ObservationSchedule | None]:
    """Build separate accrual/payment and observation schedules from the same roll dates.

    Set build_observations=False for fixed legs. A matching or slower reset
    produces one fixing per accrual period. A faster reset subdivides each
    period on the observation calendar for averaged or compounded coupons.
    """
    direction = resolve_direction(direction, first_regular, last_regular)
    # 1. Generate boundary dates
    boundaries = generate_schedule(
        start_date=effective,
        end_date=maturity,
        frequency=frequency,
        first_regular_date=first_regular,
        last_regular_date=last_regular,
        roll_convention=roll,
        direction=direction,
    )

    # 2. Accrual grid — BDC-adjust the generated roll dates. Explicit endpoints
    #    (effective/maturity/first/last regular) flow raw only when adjust_endpoints=False.
    protected = None
    if not adjust_endpoints:
        protected = {d.to_numpy() for d in (effective, maturity, first_regular, last_regular) if d is not None}
    is_stub = np.zeros(boundaries.size - 1, dtype=np.bool_)
    if frequency is Frequency.Once and (
        (first_regular is not None and first_regular != effective)
        or (last_regular is not None and last_regular != maturity)
    ):
        raise ValueError("a single payment cannot have interior regular boundaries")
    if first_regular is not None and first_regular != effective:
        is_stub[0] = True
    if last_regular is not None and last_regular != maturity:
        is_stub[-1] = True

    raw = boundaries
    keep = None
    if bdc is not BDC.NoAdjustment:
        boundaries = adjust_schedule_boundaries(
            raw, bdc, calendar, protected=protected, adjust_endpoints=adjust_endpoints
        )
        keep = boundaries[1:] > boundaries[:-1]
        if keep.all():
            keep = None
        else:
            if (boundaries[1:] < boundaries[:-1]).any() or not keep.any():
                raise ValueError("adjusted accrual dates must be ordered and span at least one period")
            boundaries = np.concatenate((boundaries[:1], boundaries[1:][keep]))
            is_stub = is_stub[keep]
    accrual_starts = boundaries[:-1]
    accrual_ends = boundaries[1:]

    # 3. Roll the adjusted end, then apply the delay. Avoid rolling the same grid twice.
    pay_cal = payment_calendar if payment_calendar is not None else calendar
    pay_bdc = bdc_pay if bdc_pay is not None else bdc
    payment_dates = accrual_ends
    if pay_bdc is not BDC.NoAdjustment and (not adjust_endpoints or pay_cal != calendar or bdc is BDC.NoAdjustment):
        payment_dates = _dt_utils.adjust_date(accrual_ends.copy(), pay_bdc, pay_cal)
    if payment_delay is not None:
        payment_dates = _dt_utils.add_term(payment_dates.copy(), payment_delay, pay_bdc, pay_cal)

    payment = PaymentSchedule(
        accrual_starts=accrual_starts,
        accrual_ends=accrual_ends,
        payment_dates=payment_dates,
        period_fracs=period_fractions(day_count_method, accrual_starts, accrual_ends),
        is_stub=is_stub,
    )
    if not build_observations:
        return payment, None

    # 4. Fixing windows, keyed off reset vs payment frequency + fixing type.
    #    Frequency is an IntEnum ordered slow > fast — except Once (0), the slowest of all —
    #    so any other reset is faster than a single payment.
    reset_cal = observation_calendar or calendar
    reset_faster = (
        reset_frequency is not None
        and reset_frequency is not Frequency.Once
        and reset_frequency != frequency
        and (frequency == Frequency.Once or reset_frequency < frequency)
    )
    if reset_faster:
        if fixing_type == FixingType.Advance:
            raise NotImplementedError("in-advance aggregation over intra-period fixings is unsupported")
        # Arrears intra-period: sub-periods at reset_frequency (Daily = every business
        # day, the classic RFR grid), then lookback/lockout on those sub-periods.
        sub_boundaries = None
        if reset_frequency > Frequency.Daily:
            sub = generate_schedule(
                start_date=effective,
                end_date=maturity,
                frequency=reset_frequency,
                first_regular_date=first_regular,
                last_regular_date=last_regular,
                roll_convention=roll,
                direction=direction,
            )
            sub_boundaries = adjust_schedule_boundaries(
                sub, bdc, reset_cal, protected=protected, adjust_endpoints=adjust_endpoints
            )
        return payment, build_observation_grid(
            accrual_starts=accrual_starts,
            accrual_ends=accrual_ends,
            calendar=reset_cal,
            day_count=day_count_method,
            lookback=rate_lookback,
            lockout=rate_lockout,
            # Default by what a fixing is: an overnight print on the daily grid (ISDA Lookback), the
            # rate over the whole sub-period on a term grid (ObservationShift).
            lookback_style=lookback_style
            if lookback_style is not None
            else (LookbackStyle.ObservationShift if sub_boundaries is not None else LookbackStyle.Lookback),
            sub_boundaries=sub_boundaries,
        )
    if reset_frequency is None or reset_frequency == frequency:
        # Match by contractual period, even if a fixing holiday shifts a reset past its accrual start.
        reset_boundaries = boundaries
        if reset_cal != calendar and bdc is not BDC.NoAdjustment:
            reset_boundaries = adjust_schedule_boundaries(
                raw, bdc, reset_cal, protected=protected, adjust_endpoints=adjust_endpoints
            )
            if keep is not None:
                reset_boundaries = np.concatenate((reset_boundaries[:1], reset_boundaries[1:][keep]))
            if (reset_boundaries[1:] <= reset_boundaries[:-1]).any():
                raise ValueError("fixing calendar collapses an aligned reset window")
        if fixing_type is FixingType.Arrears:
            reset_starts, reset_ends = reset_boundaries[:-1], reset_boundaries[1:]
        else:
            reset_starts, reset_ends = _single_fixing_windows(
                reset_boundaries, reset_boundaries[:-1], fixing_type, bdc, reset_cal, frequency
            )
    else:  # slower reset (super-period): its own grid at reset_frequency
        reset_boundaries = generate_schedule(
            start_date=effective,
            end_date=maturity,
            frequency=reset_frequency,
            first_regular_date=first_regular,
            last_regular_date=last_regular,
            roll_convention=roll,
            direction=direction,
        )
        reset_boundaries = adjust_schedule_boundaries(
            reset_boundaries, bdc, reset_cal, protected=protected, adjust_endpoints=adjust_endpoints
        )
        reset_starts, reset_ends = _single_fixing_windows(
            reset_boundaries, accrual_starts, fixing_type, bdc, reset_cal, reset_frequency
        )

    # Aligned and slower resets share the interest grid without copying it.
    return payment, ObservationSchedule(
        fixing_starts=reset_starts,
        fixing_ends=reset_ends,
        weights=payment.period_fracs,
        interest_starts=accrual_starts,
        interest_ends=accrual_ends,
    )


def governing_index(anchors: np.ndarray, accrual_starts: np.ndarray) -> np.ndarray:
    """Index of the dated event governing each accrual period.

    An event governs every period starting on or after its anchor and before the next
    anchor. ``side="right"`` makes a period starting exactly on an anchor take that event.
    Periods before the first anchor take the first event.

    Parameters
    ----------
    anchors : ndarray of datetime64[D], shape (n_events,)
        Strictly increasing event dates.
    accrual_starts : ndarray of datetime64[D], shape (n_periods,)

    Returns
    -------
    ndarray of intp, shape (n_periods,)
    """
    index = np.searchsorted(anchors, accrual_starts, side="right") - 1
    np.clip(index, 0, anchors.shape[0] - 1, out=index)
    return index


def align_anchors(anchors: np.ndarray, schedule: PaymentSchedule, bdc: BDC, calendar: str, *, path: str) -> np.ndarray:
    """Roll dated events onto the accrual grid and check that each later event starts a period.

    An anchor on an unadjusted roll date rolls to the same business day as the accrual
    boundary. Anchors on or before the first accrual start govern the first period.

    Parameters
    ----------
    anchors : ndarray of datetime64[D], shape (n_events,)
        Authored event dates.
    schedule : PaymentSchedule
        The leg's generated grid.
    bdc : BDC
        Business-day convention applied to the accrual boundaries.
    calendar : str
        Calendar applied to the accrual boundaries.
    path : str
        Contract path of the events, used in the error message.

    Returns
    -------
    ndarray of datetime64[D], shape (n_events,)
        Adjusted anchors for ``governing_index``.

    Raises
    ------
    ValueError
        If an event after the first period does not start an accrual period.
    """
    adjusted = _dt_utils.adjust_date(anchors, bdc, calendar)
    starts = schedule.accrual_starts
    # starts is sorted: an anchor starts a period when the insertion point holds an equal date.
    position = np.searchsorted(starts, adjusted)
    on_grid = starts[np.minimum(position, starts.shape[0] - 1)] == adjusted
    misaligned = (adjusted > starts[0]) & ~on_grid
    if misaligned.any():
        i = int(np.flatnonzero(misaligned)[0])
        k = int(position[i]) - 1
        raise ValueError(
            f"{path}[{i}].start_date {anchors[i]} does not start an accrual period; "
            f"it falls inside the period {starts[k]} to {schedule.accrual_ends[k]}"
        )
    return adjusted
