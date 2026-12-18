"""Amortisation: what a leg has outstanding over each accrual period.

Two ways to say it, one truth the compiler reads (the per-period notional array):

- **Generated** (``StraightLine``, ``LevelPay``): computed here from the leg's amortisation
  window — ``amort_start`` (interest-only before it), ``amort_end`` (the balloon date: whatever
  is outstanding is repaid there, and it may precede maturity), ``amortization_term`` (the
  horizon the schedule is solved on; longer than the window leaves a balloon) and
  ``principal_frequency`` (the coupon frequency or a slower multiple of it).
- **Custom** (:class:`NotionalSchedule`): dated events saying "from this accrual period the
  outstanding is X" — known curtailments, a seasoned loan's actual history.

A level payment is re-solved only when the coupon rate changes (a fixed step-up here; an ARM
reset in general), from the balance then outstanding over the remaining horizon, and held until
the next change.  On a floating leg the rate is only known at reprice time, so the balance path is
a *kernel stage* (a per-leg recursion over the projected rates, between the rate and cash stages),
not a compile-time column; that stage is not built yet, so ``LevelPay`` on a floating leg raises.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quant_toolkit.common.object.serializer import serializable
from quant_toolkit.finance.dates import BDC, Date, Frequency, Term
from quant_toolkit.finance.dates.utils import add_term
from quant_toolkit.finance.instruments.enums import AmortizationType, PrincipalExchange
from quant_toolkit.finance.instruments.schedules.base_schedule import BaseEvent, BaseSchedule
from quant_toolkit.finance.instruments.schedules.payment_schedule import (
    PaymentSchedule,
    build_payment_schedule,
    governing_index,
)

FloatArray = np.ndarray
DateArray = np.ndarray


@serializable("NotionalEvent")
@dataclass
class NotionalEvent(BaseEvent):
    """From the accrual period starting on ``start_date``, ``notional`` is outstanding."""

    notional: float = 0.0


@serializable("NotionalSchedule")
@dataclass
class NotionalSchedule(BaseSchedule):
    """Dated outstanding notionals; periods before the first event carry the leg's face."""

    events: list[NotionalEvent] = field(default_factory=list)

    def profile(self, accrual_starts: DateArray, face: float) -> FloatArray:
        """Outstanding notional over each accrual period.

        Parameters
        ----------
        accrual_starts : ndarray of datetime64[D], shape (n_periods,)
        face : float
            Outstanding before the first event.

        Returns
        -------
        ndarray of float64, shape (n_periods,)
        """
        dates = np.array([event.start_date.to_numpy() for event in self.events], dtype="datetime64[D]")
        values = np.array([float(event.notional) for event in self.events])
        return dated_balances(dates, values, face, accrual_starts)


def dated_balances(anchors: DateArray, balances: FloatArray, face: float, accrual_starts: DateArray) -> FloatArray:
    """Outstanding notional over each period from dated balance changes.

    Parameters
    ----------
    anchors : ndarray of datetime64[D], shape (n_events,)
        Strictly increasing dates from which each balance applies.
    balances : ndarray of float64, shape (n_events,)
        Unsigned balance outstanding from the matching anchor.
    face : float
        Balance before the first anchor.
    accrual_starts : ndarray of datetime64[D], shape (n_periods,)

    Returns
    -------
    ndarray of float64, shape (n_periods,)
        The balance whose anchor is the last on or before each period start.
    """
    values = np.concatenate(([face], balances))
    return values[np.searchsorted(anchors, accrual_starts, side="right")]


def principal_flows(
    schedule: PaymentSchedule, balances: FloatArray, exchange: PrincipalExchange
) -> tuple[DateArray, FloatArray]:
    """Principal cash implied by a balance profile and the exchange instruction.

    ``Initial`` pays ``-balances[0]`` on the first accrual start. ``Final`` settles each
    drop in the balance on that period's payment date, including the remaining balance
    on the last payment date, so a bullet repays once and an amortizer once per step.
    Signs are from the holder of an unsigned leg. The product applies pay or receive.

    Parameters
    ----------
    schedule : PaymentSchedule
        The leg's accrual and payment grid.
    balances : ndarray of float64, shape (n_periods,)
        Outstanding notional over each accrual period.
    exchange : PrincipalExchange

    Returns
    -------
    dates : ndarray of datetime64[D], shape (n_flows,)
    amounts : ndarray of float64, shape (n_flows,)
        The initial exchange first, then repayments in payment-date order.
    """
    dates: list[DateArray] = []
    amounts: list[FloatArray] = []
    if exchange.initial:
        dates.append(schedule.accrual_starts[:1])
        amounts.append(-balances[:1])
    if exchange.final:
        paydown = balances - np.append(balances[1:], 0.0)
        paid = np.flatnonzero(paydown)
        dates.append(schedule.payment_dates[paid])
        amounts.append(paydown[paid])
    if not dates:
        return np.empty(0, dtype="datetime64[D]"), np.empty(0, dtype=np.float64)
    return np.concatenate(dates), np.concatenate(amounts)


def notional_profile(leg, schedule: PaymentSchedule) -> FloatArray:
    """The legacy leg's outstanding notional over each period of its payment schedule.

    Parameters
    ----------
    leg : CommonInstrument
    schedule : PaymentSchedule
        The leg's own accrual grid.

    Returns
    -------
    ndarray of float64, shape (n_periods,)

    Raises
    ------
    ValueError
        If a principal date does not fall on a coupon payment date.
    NotImplementedError
        For ``LevelPay`` on a leg with a floating coupon segment.
    """
    face = float(leg.notional)
    kind = leg.amortization
    if kind is AmortizationType.Bullet:
        return np.full(schedule.n_periods, face)
    if kind is AmortizationType.Custom:
        return leg.notional_schedule.profile(schedule.accrual_starts, face)
    anchors = rates = None
    if kind is AmortizationType.LevelPay:
        events = leg.coupon_schedule.events
        anchors = np.array([event.start_date.to_numpy() for event in events], dtype="datetime64[D]")
        rates = np.array([np.nan if event.coupon_type.is_floating else float(event.coupon_rate) for event in events])
    return generated_balances(
        leg,
        schedule,
        face,
        kind,
        start=leg.amort_start,
        end=leg.amort_end,
        term=leg.amortization_term,
        frequency=leg.principal_frequency,
        coupon_anchors=anchors,
        coupon_rates=rates,
    )


def generated_balances(
    grid,
    schedule: PaymentSchedule,
    face: float,
    method: AmortizationType,
    *,
    start: Date | None = None,
    end: Date | None = None,
    term: Term | None = None,
    frequency: Frequency | None = None,
    coupon_anchors: DateArray | None = None,
    coupon_rates: FloatArray | None = None,
) -> FloatArray:
    """Outstanding notional over each period for a ``StraightLine`` or ``LevelPay`` rule.

    Parameters
    ----------
    grid : Leg or CommonInstrument
        Supplies the effective and maturity dates, payment frequency, day count,
        business-day convention, payment calendar, roll and direction.
    schedule : PaymentSchedule
        The leg's own accrual grid.
    face : float
        Opening unsigned balance.
    method : AmortizationType
        ``StraightLine`` or ``LevelPay``.
    start, end : Date, optional
        Amortization window: interest only before ``start``, the remaining balance falls
        due at ``end``. Default to the effective date and maturity.
    term : Term, optional
        Horizon from ``start`` over which payments are sized. Defaults to the window.
    frequency : Frequency, optional
        Principal frequency, the payment frequency or a slower multiple of it.
    coupon_anchors : ndarray of datetime64[D], shape (n_events,), optional
        Dates from which each coupon event governs. Required for ``LevelPay``.
    coupon_rates : ndarray of float64, shape (n_events,), optional
        Fixed rate of each event, NaN for an index-linked event. Required for ``LevelPay``.

    Returns
    -------
    ndarray of float64, shape (n_periods,)

    Raises
    ------
    ValueError
        If a principal date does not fall on a coupon payment date (the principal frequency
        must be the coupon frequency or a slower multiple, counted from ``start``).
    NotImplementedError
        For ``LevelPay`` when any coupon event is index-linked.
    """
    amort_start: Date = start or grid.effective
    amort_end: Date = end or grid.maturity
    term_end: Date = add_term(amort_start, term, BDC.NoAdjustment, "no_holidays") if term is not None else amort_end
    principal_frequency: Frequency = frequency or grid.payment_frequency

    # Principal periods over the solve horizon, on the leg's own roll and calendar.
    horizon = build_payment_schedule(
        amort_start,
        term_end,
        principal_frequency,
        grid.day_count_method,
        grid.business_day_convention,
        grid.pay_calendar,
        roll=grid.roll_convention,
        direction=grid.direction,
    )
    principal_dates = horizon.accrual_ends  # K principal dates; a paydown lands on each
    amort_end_np = np.datetime64(amort_end.to_numpy(), "D")
    inside = principal_dates <= amort_end_np
    if not np.isin(principal_dates[inside], schedule.accrual_ends).all():
        raise ValueError(
            f"principal dates at {principal_frequency.name} from {amort_start} do not all fall on coupon payment "
            "dates; the principal frequency must be the coupon frequency or a slower multiple of it"
        )

    if method is AmortizationType.StraightLine:
        paydown = np.full(principal_dates.size, face / principal_dates.size)
        # Balance before each principal period, then after the last.
        balances = face - np.concatenate([[0.0], np.cumsum(paydown)])
    elif method is AmortizationType.LevelPay:
        balances = _level_pay_balances(face, horizon, coupon_anchors, coupon_rates)
    else:
        raise ValueError(f"{method.name} does not generate a balance profile")

    # Contract periods: outstanding = balance entering the principal period that contains the
    # period's start; face before amort_start (k = 0); zero from the balloon date on.
    k = np.searchsorted(principal_dates, schedule.accrual_starts, side="right")
    out = balances[k]
    out[schedule.accrual_starts >= amort_end_np] = 0.0
    return out


def _level_pay_balances(
    face: float, horizon: PaymentSchedule, coupon_anchors: DateArray | None, coupon_rates: FloatArray | None
) -> FloatArray:
    """Balance entering each principal period of ``horizon`` (and after the last), annuity-style.

    The payment is solved from the balance outstanding whenever the coupon rate changes, over the
    periods that remain, at that rate; between changes it is held.  Exact for any accrual
    fractions: ``P = B / Σ_i Π_{j≤i} 1 / (1 + r τ_j)``.
    """
    if coupon_anchors is None or coupon_rates is None:
        raise ValueError("LevelPay requires the coupon anchors and fixed rates")
    if np.isnan(coupon_rates).any():
        raise NotImplementedError(
            "LevelPay on a floating leg re-solves the payment from each reset's rate, so the balance path "
            "depends on the projected rates and belongs to a reprice-time kernel stage, not a compile-time "
            "profile; that stage is not built yet"
        )
    rates = coupon_rates[governing_index(coupon_anchors, horizon.accrual_starts)]
    fracs = horizon.period_fracs
    balances = np.empty(fracs.size + 1)
    balance = face
    payment = 0.0
    for k in range(fracs.size):
        balances[k] = balance
        if k == 0 or rates[k] != rates[k - 1]:
            growth = 1.0 + rates[k] * fracs[k:]
            payment = balance / np.cumprod(1.0 / growth).sum()
        balance = balance * (1.0 + rates[k] * fracs[k]) - payment
    balances[-1] = max(balance, 0.0)  # fully amortising solves to zero up to rounding
    return balances
