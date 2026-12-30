"""Lower signed legs into market-independent cashflow and observation arrays."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from quant_toolkit.common.registry import register_with
from quant_toolkit.finance.dates import Term
from quant_toolkit.finance.dates.term import TermType
from quant_toolkit.finance.instruments.enums import AmortizationType
from quant_toolkit.finance.instruments.leg import CouponRow, CouponSchedule, Leg, NotionalSchedule
from quant_toolkit.finance.instruments.priceable import pricer_registry
from quant_toolkit.finance.products import BasisSwap, Deposit, FixedFloatSwap, Fra
from quant_toolkit.finance.instruments.schedules.amortization import (
    dated_balances,
    generated_balances,
    principal_flows,
)
from quant_toolkit.finance.instruments.schedules.observation import ObservationSchedule
from quant_toolkit.finance.instruments.schedules.payment_schedule import (
    PaymentSchedule,
    align_anchors,
    build_leg_schedules,
    governing_index,
)
from quant_toolkit.finance.pricing.engines import select_backend
from quant_toolkit.finance.pricing.kernels import CouponTerms, LegSpec, compile_portfolio
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.results import PricingResult
from quant_toolkit.finance.pricing.types import Backend


@runtime_checkable
class LegInstrument(Protocol):
    """A contract made of signed legs plus the labels that resolve its curves."""

    currency: str
    funding_id: str

    @property
    def legs(self) -> tuple[tuple[Leg, float], ...]: ...


def _business_days(term: Term | None) -> int:
    """Business-day count from a Term lag (0 if unset / not business-day denominated)."""
    if term is None or term.term_type != TermType.BusinessDays:
        return 0
    return int(term.term_length)


def projection_curve_name(leg: Leg, default: str | None = None) -> str | None:
    """Use the projection key validated by the floating coupon."""
    key = leg.rate_index
    return str(key) if key is not None else default


def leg_spec(leg: Leg, sign: float, discount_curve: str, projection_curve: str | None, instrument: int) -> LegSpec:
    """Lower one leg to numbers: grids, per-period coupon terms, balances and principal flows.

    Parameters
    ----------
    leg : Leg
        Unsigned, validated contract terms. The owning product validates its legs.
    sign : float
        +1 receive, -1 pay.
    discount_curve : str
        Funding curve name.
    projection_curve : str or None
        Projection curve name for index-linked periods, usually from ``projection_curve_name``.
        Ignored on a wholly fixed leg.
    instrument : int
        Index of the owning instrument within the batch.

    Raises
    ------
    ValueError
        If a dated coupon or balance event, or a generated principal date, does not fall on
        the generated accrual grid.
    NotImplementedError
        For level-pay amortization on a leg with an index-linked period.
    """
    coupon = leg.coupon
    floating = leg.has_floating
    schedule, observations = _leg_schedules(leg, floating)
    starts = schedule.accrual_starts
    if isinstance(coupon, CouponSchedule):
        rows = [event.coupon.to_row() for event in coupon.events]
        anchors = np.array([event.start_date.to_numpy() for event in coupon.events], dtype="datetime64[D]")
        anchors = align_anchors(
            anchors, schedule, leg.payment.bdc_accrual, leg.payment.accrual_calendar, path="coupon.events"
        )
        governing = governing_index(anchors, starts)
    else:
        rows = [coupon.to_row()]
        anchors = starts[:1]  # one rule governs every period; level pay still needs an anchor
        governing = np.zeros(schedule.n_periods, dtype=np.intp)
    balances = _leg_balances(leg, schedule, anchors, rows)
    dates, amounts = principal_flows(schedule, balances, leg.principal.exchange)
    return LegSpec(
        payment_schedule=schedule,
        observation_schedule=observations,
        coupon=CouponTerms.from_events(rows, governing),
        sign=sign,
        discount_curve=discount_curve,
        projection_curve=projection_curve if floating else None,
        notional=balances,
        instrument=instrument,
        principal_dates=dates,
        principal_amounts=amounts,
    )


def _leg_schedules(leg: Leg, floating: bool) -> tuple[PaymentSchedule, ObservationSchedule | None]:
    """Accrual, payment, reset and observation grids from the leg and its observation terms."""
    observation = leg.observation
    payment = leg.payment
    return build_leg_schedules(
        effective=leg.effective,
        maturity=leg.maturity,
        frequency=payment.payment_frequency,
        day_count_method=payment.day_count_method,
        bdc=payment.bdc_accrual,
        calendar=payment.accrual_calendar,
        roll=payment.roll_convention,
        direction=payment.direction,
        payment_delay=payment.payment_delay,
        payment_calendar=payment.payment_calendar,
        bdc_pay=payment.bdc_pay,
        first_regular=leg.first_regular_accrual_date,
        last_regular=leg.last_regular_accrual_date,
        reset_frequency=observation.reset_frequency if floating else None,
        fixing_type=observation.fixing_type,
        build_observations=floating,
        observation_calendar=observation.calendar if floating else None,
        rate_lookback=_business_days(observation.lookback),
        rate_lockout=_business_days(observation.lockout),
        lookback_style=observation.lookback_style,
    )


def _leg_balances(leg: Leg, schedule: PaymentSchedule, anchors: np.ndarray, rows: Sequence[CouponRow]) -> np.ndarray:
    """Outstanding balance per period from the principal's rule or dated balances."""
    principal = leg.principal
    face = float(principal.notional)
    rule = principal.amortization
    if isinstance(rule, NotionalSchedule):
        dates = np.array([event.start_date.to_numpy() for event in rule.events], dtype="datetime64[D]")
        dates = align_anchors(
            dates, schedule, leg.payment.bdc_accrual, leg.payment.accrual_calendar, path="principal.amortization.events"
        )
        values = np.array([float(event.notional) for event in rule.events])
        return dated_balances(dates, values, face, schedule.accrual_starts)
    if rule.method is AmortizationType.Bullet:
        return np.full(schedule.n_periods, face)
    rates = None
    if rule.method is AmortizationType.LevelPay:
        rates = np.array([np.nan if row.rate_kind.is_floating else row.fixed_rate for row in rows], dtype=np.float64)
    return generated_balances(
        leg,
        schedule,
        face,
        rule.method,
        start=rule.start,
        end=rule.end,
        term=rule.term,
        frequency=rule.frequency,
        coupon_anchors=anchors,
        coupon_rates=rates,
    )


@register_with(pricer_registry, BasisSwap, overwrite=True)
@register_with(pricer_registry, FixedFloatSwap, overwrite=True)
@register_with(pricer_registry, Deposit, overwrite=True)
@register_with(pricer_registry, Fra, overwrite=True)
class LegPricer:
    """Compiles leg-bearing instruments to columnar inputs and prices them against a MarketContext."""

    default_backend = Backend.Numpy

    def compile(
        self,
        instruments: Sequence[LegInstrument],
        *,
        backend: Backend | None = None,
        gradient_backend: Backend | None = None,
    ) -> PricingProgram:
        legs: list[LegSpec] = []
        spread_legs: list[int] = []
        for index, instrument in enumerate(instruments):
            if isinstance(instrument, BasisSwap):
                spread_legs.append(len(legs) + (1 if instrument.spread_on == "pay" else 0))
            for leg, sign in instrument.legs:
                discount = leg.discount_curve_name(instrument.funding_id)
                legs.append(leg_spec(leg, sign, discount, projection_curve_name(leg), index))
        return PricingProgram(
            inputs=compile_portfolio(legs),
            backend=select_backend(backend, self.default_backend),
            spread_legs=tuple(spread_legs),
            gradient_backend=gradient_backend,
        )

    def price(self, instruments: Sequence[LegInstrument], market, *, backend: Backend | None = None) -> PricingResult:
        return self.compile(instruments, backend=backend).price(market)
