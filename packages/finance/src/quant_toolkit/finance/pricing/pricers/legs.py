"""LegPricer — the one lowering from leg-bearing instruments to a compiled program.

Any instrument that exposes ``legs`` (``(Leg, sign)`` or ``(CommonInstrument, sign)`` pairs),
``currency``, ``index_name`` and ``funding_id`` prices here: swaps, deposits, FRAs, futures
underlyings.  Lowering resolves each leg's payment and observation grids, the governing coupon
per period, balances, principal flows and curve names into a numeric ``LegSpec``; the compiler
then only assembles portfolio arrays.  The market is passed to ``price`` (never stored on the
instrument), so the same compiled program reprices across scenarios cheaply.

A composed :class:`~quant_toolkit.finance.instruments.leg.Leg` lowers directly.  The legacy
``CommonInstrument`` path stays until its last product moves (stage 3 of the leg migration).
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from quant_toolkit.common.registry import register_with
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import Term
from quant_toolkit.finance.dates.term import TermType
from quant_toolkit.finance.instruments.common_instrument import CommonInstrument
from quant_toolkit.finance.instruments.enums import AmortizationType, CouponType, MarginTreatment
from quant_toolkit.finance.instruments.leg import CouponSchedule, FixedCoupon, Leg, NotionalSchedule
from quant_toolkit.finance.instruments.leg.coupon import Coupon
from quant_toolkit.finance.instruments.priceable import pricer_registry
from quant_toolkit.finance.instruments.resolution.builders import Deposit, Fra, Swap
from quant_toolkit.finance.instruments.resolution.resolver import curve_name, funding_curve_name
from quant_toolkit.finance.instruments.schedules.amortization import (
    dated_balances,
    generated_balances,
    notional_profile,
    principal_flows,
)
from quant_toolkit.finance.instruments.schedules.payment_schedule import (
    PaymentSchedule,
    align_anchors,
    build_payment_schedule,
    governing_index,
)
from quant_toolkit.finance.pricing.engines import select_backend
from quant_toolkit.finance.pricing.kernels import NO_CAP, NO_FLOOR, CouponTerms, LegSpec, compile_portfolio
from quant_toolkit.finance.pricing.kernels.compiler import CouponRow
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.results import PricingResult
from quant_toolkit.finance.pricing.types import Backend, RateKind

LegTerms = Leg | CommonInstrument

_LEGACY_KIND = {
    CouponType.Zero: RateKind.Fixed,
    CouponType.Fixed: RateKind.Fixed,
    CouponType.Floating: RateKind.Float,
    CouponType.GeometricAveraged: RateKind.Compounded,
    CouponType.ArithmeticAveraged: RateKind.Averaged,
}


@runtime_checkable
class LegInstrument(Protocol):
    """A contract made of signed legs plus the labels that resolve its curves."""

    currency: str
    index_name: str
    funding_id: str

    @property
    def legs(self) -> tuple[tuple[LegTerms, float], ...]: ...


def _business_days(term: Term | None) -> int:
    """Business-day count from a Term lag (0 if unset / not business-day denominated)."""
    if term is None or term.term_type != TermType.BusinessDays:
        return 0
    return int(term.term_length)


def _bound(value: float | None, sentinel: float) -> float:
    """Map a bound to a column value. Only ``None`` means no bound, so a 0% floor survives."""
    return sentinel if value is None else float(value)


def projection_curve_name(leg: LegTerms, default: str) -> str:
    """The leg's projection curve: its ``rate_index`` key (``'USD.SOFR.1D'``) when set, else ``default``.

    Lets a basis swap's legs project off different indices without any product-level field.

    Raises
    ------
    ValueError
        If the label is not a projection key (``CCY.INDEX.TENOR``).
    """
    label = leg.rate_index
    if not label:
        return default
    try:
        key = CurveKey.parse(label)
    except ValueError as exc:
        raise ValueError(f"leg rate_index {label!r} is not a curve key: {exc}") from None
    if key.is_discount:
        raise ValueError(f"leg rate_index {label!r} is a discount key; a floating leg projects off 'CCY.INDEX.TENOR'")
    return str(key)


def leg_spec(leg: LegTerms, sign: float, discount_curve: str, projection_curve: str, instrument: int) -> LegSpec:
    """Lower one leg to numbers: grids, per-period coupon terms, balances and principal flows.

    Parameters
    ----------
    leg : Leg or CommonInstrument
        Unsigned contract terms. A ``Leg`` is validated and lowered directly.
    sign : float
        +1 receive, -1 pay.
    discount_curve : str
        Funding curve name.
    projection_curve : str
        Projection curve name for index-linked periods, usually from ``projection_curve_name``.
        Ignored on a wholly fixed leg.
    instrument : int
        Index of the owning instrument within the batch.

    Raises
    ------
    ValidationException
        If a ``Leg`` fails validation.
    ValueError
        If a dated coupon or balance event, or a generated principal date, does not fall on
        the generated accrual grid.
    NotImplementedError
        For level-pay amortization on a leg with an index-linked period.
    """
    if isinstance(leg, Leg):
        return _lower_leg(leg, sign, discount_curve, projection_curve, instrument)
    return _lower_common_instrument(leg, sign, discount_curve, projection_curve, instrument)


# -- composed Leg ---------------------------------------------------------------------------


def _coupon_row(coupon: Coupon) -> CouponRow:
    """Lower one fixed or floating rule to its column values."""
    if isinstance(coupon, FixedCoupon):
        return (RateKind.Fixed, float(coupon.rate), 0.0, NO_FLOOR, NO_CAP, NO_FLOOR, MarginTreatment.Inclusive)
    return (
        coupon.rate_kind,
        0.0,
        float(coupon.spread),
        _bound(coupon.index_floor, NO_FLOOR),
        _bound(coupon.cap, NO_CAP),
        _bound(coupon.floor, NO_FLOOR),
        coupon.margin_treatment,
    )


def _leg_schedule(leg: Leg, rules: Sequence[Coupon], floating: bool) -> PaymentSchedule:
    """Accrual, payment, reset and observation grids from the leg and its observation terms."""
    observation = leg.observation
    return build_payment_schedule(
        effective=leg.effective,
        maturity=leg.maturity,
        frequency=leg.payment_frequency,
        day_count_method=leg.day_count_method,
        bdc=leg.business_day_convention,
        calendar=leg.pay_calendar,
        roll=leg.roll_convention,
        direction=leg.direction,
        payment_delay=leg.payment_delay,
        first_regular=leg.first_regular_accrual_date,
        last_regular=leg.last_regular_accrual_date,
        reset_frequency=observation.reset_frequency if floating else None,
        fixing_type=observation.fixing_type,
        build_observations=any(rule.rate_kind.needs_observation_grid for rule in rules),
        observation_calendar=observation.calendar,
        rate_lookback=_business_days(observation.lookback),
        rate_lockout=_business_days(observation.lockout),
        lookback_style=observation.lookback_style,
    )


def _leg_balances(leg: Leg, schedule: PaymentSchedule, anchors: np.ndarray, rules: Sequence[Coupon]) -> np.ndarray:
    """Outstanding balance per period from the principal's rule or dated balances."""
    principal = leg.principal
    face = float(principal.notional)
    rule = principal.amortization
    if isinstance(rule, NotionalSchedule):
        dates = np.array([event.start_date.to_numpy() for event in rule.events], dtype="datetime64[D]")
        dates = align_anchors(
            dates, schedule, leg.business_day_convention, leg.pay_calendar, path="principal.amortization.events"
        )
        values = np.array([float(event.notional) for event in rule.events])
        return dated_balances(dates, values, face, schedule.accrual_starts)
    if rule.method is AmortizationType.Bullet:
        return np.full(schedule.n_periods, face)
    rates = None
    if rule.method is AmortizationType.LevelPay:
        rates = np.array([rule.rate if isinstance(rule, FixedCoupon) else np.nan for rule in rules])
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


def _lower_leg(leg: Leg, sign: float, discount_curve: str, projection_curve: str, instrument: int) -> LegSpec:
    """Direct lowering of a composed leg, without building a legacy contract."""
    leg.validate()
    coupon = leg.coupon
    rules = [event.coupon for event in coupon.events] if isinstance(coupon, CouponSchedule) else [coupon]
    floating = any(rule.rate_kind.is_floating for rule in rules)
    schedule = _leg_schedule(leg, rules, floating)
    starts = schedule.accrual_starts
    if isinstance(coupon, CouponSchedule):
        anchors = np.array([event.start_date.to_numpy() for event in coupon.events], dtype="datetime64[D]")
        anchors = align_anchors(anchors, schedule, leg.business_day_convention, leg.pay_calendar, path="coupon.events")
        governing = governing_index(anchors, starts)
    else:
        anchors = starts[:1]  # one rule governs every period; level pay still needs an anchor
        governing = np.zeros(schedule.n_periods, dtype=np.intp)
    rows = [_coupon_row(rule) for rule in rules]
    balances = _leg_balances(leg, schedule, anchors, rules)
    dates, amounts = principal_flows(schedule, balances, leg.principal.exchange)
    return LegSpec(
        schedule=schedule,
        coupon=CouponTerms.from_events(rows, governing),
        sign=sign,
        discount_curve=discount_curve,
        projection_curve=projection_curve if floating else None,
        notional=balances,
        instrument=instrument,
        principal_dates=dates,
        principal_amounts=amounts,
    )


# -- legacy CommonInstrument ----------------------------------------------------------------


def _legacy_row(event) -> CouponRow:
    """Lower one legacy CouponEvent to its column values."""
    return (
        _LEGACY_KIND.get(event.coupon_type, RateKind.Fixed),
        float(getattr(event, "coupon_rate", 0.0) or 0.0),
        float(getattr(event, "spread", 0.0) or 0.0),
        _bound(getattr(event, "index_floor", None), NO_FLOOR),
        _bound(getattr(event, "cap", None), NO_CAP),
        _bound(getattr(event, "floor", None), NO_FLOOR),
        getattr(event, "margin_treatment", MarginTreatment.Inclusive),
    )


def _lower_common_instrument(
    leg: CommonInstrument, sign: float, discount_curve: str, projection_curve: str, instrument: int
) -> LegSpec:
    """Lower the legacy flat contract. Removed with ``CommonInstrument`` at stage 3."""
    schedule = build_payment_schedule(
        effective=leg.effective,
        maturity=leg.maturity,
        frequency=leg.payment_frequency,
        day_count_method=leg.day_count_method,
        bdc=leg.business_day_convention,
        calendar=leg.pay_calendar,
        roll=leg.roll_convention,
        direction=leg.direction,
        payment_delay=leg.payment_delay,
        first_regular=leg.first_regular_accrual_date,
        last_regular=leg.last_regular_accrual_date,
        reset_frequency=leg.reset_frequency,
        fixing_type=leg.fixing_type,
        build_observations=leg.needs_observation_grid,
        observation_calendar=leg.rate_calendar,
        rate_lookback=_business_days(leg.rate_lookback),
        rate_lockout=_business_days(leg.rate_lockout),
        lookback_style=leg.lookback_style,
    )
    events = leg.coupon_schedule.events
    anchors = np.array([event.start_date.to_numpy() for event in events], dtype="datetime64[D]")
    governing = governing_index(anchors, schedule.accrual_starts)
    balances = notional_profile(leg, schedule)
    dates, amounts = principal_flows(schedule, balances, leg.principal_exchange)
    return LegSpec(
        schedule=schedule,
        coupon=CouponTerms.from_events([_legacy_row(event) for event in events], governing),
        sign=sign,
        discount_curve=discount_curve,
        projection_curve=projection_curve if leg.is_floating else None,
        notional=balances,
        instrument=instrument,
        principal_dates=dates,
        principal_amounts=amounts,
    )


@register_with(pricer_registry, Swap, overwrite=True)
@register_with(pricer_registry, Deposit, overwrite=True)
@register_with(pricer_registry, Fra, overwrite=True)
class LegPricer:
    """Compiles leg-bearing instruments to columnar inputs and prices them against a MarketContext."""

    default_backend = Backend.Numpy

    def compile(self, instruments: Sequence[LegInstrument], *, backend: Backend | None = None) -> PricingProgram:
        legs: list[LegSpec] = []
        for index, instrument in enumerate(instruments):
            discount = funding_curve_name(instrument.currency, instrument.funding_id)
            projection = curve_name(instrument.currency, instrument.index_name)
            for leg, sign in instrument.legs:
                legs.append(leg_spec(leg, sign, discount, projection_curve_name(leg, projection), index))
        return PricingProgram(inputs=compile_portfolio(legs), backend=select_backend(backend, self.default_backend))

    def price(self, instruments: Sequence[LegInstrument], market, *, backend: Backend | None = None) -> PricingResult:
        return self.compile(instruments, backend=backend).price(market)
