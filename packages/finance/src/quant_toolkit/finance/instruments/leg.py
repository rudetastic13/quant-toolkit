"""Experimental composed leg contracts.

Import directly from this module. Each leg has one coupon definition and one
balance definition. Flat coupons follow the effective date, while explicitly
dated events keep their anchors. Only the adapter materializes the existing
pricing contract. No market data or numerical grids are needed at construction.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, replace
from math import isfinite
from typing import Self

from quant_toolkit.common.object import Validatable, ValidationResult
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Direction, Frequency, Roll, Term
from quant_toolkit.finance.dates.enums import FixingType
from quant_toolkit.finance.dates.term import TermType
from quant_toolkit.finance.instruments.common_instrument import CommonInstrument
from quant_toolkit.finance.instruments.enums import AmortizationType, CouponType, PrincipalExchange
from quant_toolkit.finance.instruments.schedules import (
    CouponSchedule,
    FixedCouponEvent,
    FloatingCouponEvent,
    NotionalSchedule,
)
from quant_toolkit.finance.instruments.schedules.observation import LookbackStyle


@dataclass(frozen=True)
class FixedCoupon(Validatable):
    """One annual decimal rate for the life of the leg, e.g. 0.04 for 4%."""

    rate: float

    def __post_init__(self) -> None:
        self.validate()

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if self.rate is None or not isfinite(self.rate):
            result.add_failure("fixed rate must be finite")
        return result


@dataclass(frozen=True)
class FloatingCoupon(Validatable):
    """One index-linked coupon rule for the life of the leg.

    Parameters
    ----------
    rate_index : str
        Projection curve key, e.g. ``"USD.SOFR.1D"``.
    coupon_type : CouponType
        Simple floating, arithmetic average or geometric compounding.
    spread, index_floor, floor, cap : float
        Annual decimal rates. The index floor applies before the spread.
        The floor and cap bound the resulting coupon. A missing bound leaves
        that side unrestricted.
    """

    rate_index: str
    _: KW_ONLY
    coupon_type: CouponType = CouponType.Floating
    spread: float = 0.0
    index_floor: float | None = None
    floor: float | None = None
    cap: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if not isinstance(self.rate_index, str) or self.rate_index.strip().lower() in ("", "undefined"):
            result.add_failure("floating coupon requires a rate_index")
        if not isinstance(self.coupon_type, CouponType) or not self.coupon_type.is_floating:
            result.add_failure("expected a floating coupon type")
        _validate_float_terms(self, result)
        return result


def _validate_float_terms(coupon: FloatingCoupon | FloatingCouponEvent, result: ValidationResult) -> None:
    """Apply the same rate and bound checks to flat and dated coupons."""
    if coupon.spread is None or not isfinite(coupon.spread):
        result.add_failure("spread must be finite")
    for name in ("index_floor", "floor", "cap"):
        bound = getattr(coupon, name)
        if bound is not None and not isfinite(bound):
            result.add_failure(f"{name} must be finite")
    if coupon.cap is not None and coupon.floor is not None and coupon.cap < coupon.floor:
        result.add_failure("cap is below floor")


@dataclass(frozen=True, kw_only=True)
class ObservationConvention(Validatable):
    """Reset and fixing conventions shared by all floating periods.

    ``reset_frequency=None`` uses the coupon frequency. Lookback and lockout
    are nonnegative business-day terms. The existing schedule builder chooses
    the lookback style from the reset grid when the style is omitted.
    """

    reset_frequency: Frequency | None = None
    fixing_type: FixingType = FixingType.Arrears
    calendar: str | None = None
    lookback: Term | None = None
    lockout: Term | None = None
    lookback_style: LookbackStyle | None = None

    def __post_init__(self) -> None:
        self.validate()

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if self.reset_frequency is not None and not isinstance(self.reset_frequency, Frequency):
            result.add_failure("expected a reset frequency")
        for name in ("lookback", "lockout"):
            term = getattr(self, name)
            if term is not None and (
                not isinstance(term, Term) or term.term_type != TermType.BusinessDays or term.term_length < 0
            ):
                result.add_failure(f"{name} must be a nonnegative business-day term")
        return result


@dataclass(frozen=True)
class Amortization(Validatable):
    """Contractual rule for generating the outstanding balance.

    Parameters
    ----------
    method : AmortizationType
        Bullet, StraightLine or LevelPay. For explicit balances supply a
        ``NotionalSchedule`` directly to the principal.
    start, end : Date, optional
        Amortization window, defaulting to effective date and maturity.
    term : Term, optional
        Solve horizon from the start. A longer horizon leaves a balloon.
    frequency : Frequency, optional
        Principal frequency. Defaults to the payment frequency.
    """

    method: AmortizationType = AmortizationType.Bullet
    _: KW_ONLY
    start: Date | None = None
    end: Date | None = None
    term: Term | None = None
    frequency: Frequency | None = None

    def __post_init__(self) -> None:
        self.validate()

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if not isinstance(self.method, AmortizationType) or self.method is AmortizationType.Custom:
            result.add_failure("use Bullet, StraightLine, LevelPay or supply a NotionalSchedule")
        if self.method is AmortizationType.Bullet and any(
            value is not None for value in (self.start, self.end, self.term, self.frequency)
        ):
            result.add_failure("a bullet has no amortization window, term or principal frequency")
        if self.frequency is not None and not isinstance(self.frequency, Frequency):
            result.add_failure("expected a principal frequency")
        if self.term is not None and (not isinstance(self.term, Term) or self.term.term_length <= 0):
            result.add_failure("amortization term must be positive")
        if self.start is not None and self.end is not None and self.start >= self.end:
            result.add_failure("amortization start must precede end")
        return result


@dataclass(frozen=True)
class Principal(Validatable):
    """Capital outstanding on a leg and the balance changes settled in cash.

    Parameters
    ----------
    notional : float
        Unsigned opening balance in the leg's currency. The product sets
        pay or receive direction.
    amortization : Amortization or NotionalSchedule, optional
        A generated balance rule or dated balances. A bullet is the default.
        The opening amount applies until the first explicit change.
    exchange : PrincipalExchange, optional
        Defaults to no exchanges. Initial exchanges the opening balance.
        Final settles each change and the remaining balance at maturity.
        Both includes the initial exchange and those subsequent cashflows.

    Notes
    -----
    Two legs can share a principal when they use the same contractual
    terms. Each leg checks the dates and frequencies against its own grid.
    """

    notional: float
    _: KW_ONLY
    amortization: Amortization | NotionalSchedule = Amortization()
    exchange: PrincipalExchange = PrincipalExchange.Unused

    def __post_init__(self) -> None:
        self.validate()

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if self.notional is None or not isfinite(self.notional) or self.notional < 0:
            result.add_failure("notional must be finite and nonnegative")
        if not isinstance(self.exchange, PrincipalExchange):
            result.add_failure("expected a PrincipalExchange")
        if isinstance(self.amortization, NotionalSchedule):
            previous = None
            for event in self.amortization.events:
                if previous is not None and event.start_date <= previous:
                    result.add_failure("notional dates must be strictly increasing")
                if not isfinite(event.notional) or event.notional < 0:
                    result.add_failure("scheduled balances must be finite and nonnegative")
                previous = event.start_date
        elif not isinstance(self.amortization, Amortization):
            result.add_failure("expected an Amortization or NotionalSchedule")
        return result


@dataclass(frozen=True, kw_only=True)
class Leg(Validatable):
    """One unsigned leg, ready for a product to assign its pay or receive sign.

    Parameters
    ----------
    effective, maturity : Date
        Start and end of the accrual grid.
    currency : str
        Payment currency.
    principal : Principal
        Opening notional, balance terms and principal exchanges.
    payment_frequency : Frequency
        Coupon payment frequency.
    day_count_method : DayCountMethod
        Accrual fraction convention.
    coupon : FixedCoupon or FloatingCoupon or CouponSchedule
        A rule for the whole leg or dated terms. Scheduled floating events
        must identify one common projection index across the leg.
    observation : ObservationConvention, optional
        Fixing conventions shared across floating segments.

    Notes
    -----
    Replacement validates a new contract. The existing schedule, date and
    term objects are shared by reference and must be treated as read-only.
    Payment grid alignment is checked during compilation.

    Examples
    --------
    >>> leg = Leg(
    ...     effective=Date(2026, 1, 15), maturity=Date(2031, 1, 15),
    ...     currency="USD", principal=Principal(1e6), payment_frequency=Frequency.Quarterly,
    ...     day_count_method=DayCountMethod.Actual360, coupon=FixedCoupon(0.04),
    ... )
    >>> changed = leg.replace(coupon=FixedCoupon(0.05))
    >>> leg.fixed_rate, changed.fixed_rate
    (0.04, 0.05)
    """

    effective: Date
    maturity: Date
    currency: str
    principal: Principal
    payment_frequency: Frequency
    day_count_method: DayCountMethod
    coupon: FixedCoupon | FloatingCoupon | CouponSchedule
    observation: ObservationConvention = ObservationConvention()
    business_day_convention: BDC = BDC.NoAdjustment
    roll_convention: Roll = Roll.Empty
    direction: Direction = Direction.Forward
    pay_calendar: str = "no_holidays"
    payment_delay: Term | None = None
    first_regular_accrual_date: Date | None = None
    last_regular_accrual_date: Date | None = None

    def __post_init__(self) -> None:
        self.validate()

    def _validate_impl(self) -> ValidationResult:
        result = super()._validate_impl()
        if self.effective >= self.maturity:
            result.add_failure("maturity must be after effective")
        if not isinstance(self.currency, str) or not self.currency.strip():
            result.add_failure("currency is required")
        if not isinstance(self.day_count_method, DayCountMethod) or self.day_count_method is DayCountMethod.Unused:
            result.add_failure("a day count method is required")
        if not isinstance(self.payment_frequency, Frequency):
            result.add_failure("a payment frequency is required")
        if not isinstance(self.observation, ObservationConvention):
            result.add_failure("expected an ObservationConvention")
        self._validate_coupon(result)
        self._validate_balances(result)
        return result

    def _validate_coupon(self, result: ValidationResult) -> None:
        """Check schedule coverage and projection consistency across segments."""
        if isinstance(self.coupon, (FixedCoupon, FloatingCoupon)):
            return
        if not isinstance(self.coupon, CouponSchedule):
            result.add_failure("expected a FixedCoupon, FloatingCoupon or CouponSchedule")
            return
        events = self.coupon.events
        if not events or events[0].start_date > self.effective or events[-1].start_date >= self.maturity:
            result.add_failure("coupon events must cover the effective date and start before maturity")
        previous = None
        for event in events:
            if previous is not None and event.start_date <= previous:
                result.add_failure("coupon dates must be strictly increasing")
            previous = event.start_date
            if isinstance(event, FixedCouponEvent):
                if event.coupon_rate is None or not isfinite(event.coupon_rate):
                    result.add_failure("fixed rate must be finite")
            elif isinstance(event, FloatingCouponEvent):
                if not isinstance(event.rate_index, str) or not event.rate_index.strip():
                    result.add_failure("floating coupon requires a rate_index")
                    return
                _validate_float_terms(event, result)
            else:
                result.add_failure("unsupported coupon event")
        if self.has_floating and self.rate_index is None:
            result.add_failure("scheduled floating coupons must name a single rate_index")

    def _validate_balances(self, result: ValidationResult) -> None:
        """Check the balance rule against the leg's dates and payment frequency."""
        if not isinstance(self.principal, Principal):
            result.add_failure("expected a Principal")
            return
        rule = self.principal.amortization
        if isinstance(rule, NotionalSchedule):
            if rule.events and rule.events[-1].start_date >= self.maturity:
                result.add_failure("notional events must precede maturity")
        elif rule.method.is_generated:
            if not self.effective <= (rule.start or self.effective) < (rule.end or self.maturity) <= self.maturity:
                result.add_failure("amortization window must lie inside the leg")
            if (
                rule.frequency is not None
                and isinstance(self.payment_frequency, Frequency)
                and rule.frequency < self.payment_frequency
            ):
                result.add_failure("principal frequency is faster than payment frequency")

    @property
    def notional(self) -> float:
        """Opening amount in the leg's payment currency."""
        return self.principal.notional

    @property
    def rate_index(self) -> str | None:
        """Single projection key, inferred from named events for a schedule."""
        if isinstance(self.coupon, FloatingCoupon):
            return self.coupon.rate_index
        if isinstance(self.coupon, FixedCoupon):
            return None
        indices = {
            event.rate_index.strip().upper()
            for event in self.coupon.events
            if isinstance(event, FloatingCouponEvent) and event.rate_index != "undefined"
        }
        return next(iter(indices)) if len(indices) == 1 else None

    @property
    def is_fixed(self) -> bool:
        """Whether every period has a fixed coupon, including a fixed step-up."""
        return not self.has_floating

    @property
    def has_floating(self) -> bool:
        """Whether any period needs projection, including a fixed-to-floating switch."""
        if isinstance(self.coupon, CouponSchedule):
            return any(isinstance(event, FloatingCouponEvent) for event in self.coupon.events)
        return isinstance(self.coupon, FloatingCoupon)

    @property
    def is_floating(self) -> bool:
        """Whether every period has an index-linked coupon."""
        if isinstance(self.coupon, CouponSchedule):
            return all(isinstance(event, FloatingCouponEvent) for event in self.coupon.events)
        return isinstance(self.coupon, FloatingCoupon)

    @property
    def is_mixed(self) -> bool:
        """Whether both fixed and index-linked periods occur."""
        return self.has_floating and not self.is_floating

    def _constant_rate(self) -> float | None:
        """Return the common fixed rate across the leg, including repeated equal events."""
        if isinstance(self.coupon, FixedCoupon):
            return self.coupon.rate
        if isinstance(self.coupon, CouponSchedule) and self.is_fixed:
            events = self.coupon.events
            rate = events[0].coupon_rate
            if all(event.coupon_rate == rate for event in events):
                return rate
        return None

    @property
    def is_constant_coupon(self) -> bool:
        """Whether one fixed rate applies across all coupon periods."""
        return self._constant_rate() is not None

    @property
    def fixed_rate(self) -> float:
        """Annual decimal rate, raising ValueError unless every period shares it."""
        rate = self._constant_rate()
        if rate is None:
            raise ValueError("a single fixed rate requires a constant fixed coupon")
        return rate

    def replace(self, **changes: object) -> Self:
        """Return a revalidated copy with the supplied contractual terms."""
        return replace(self, **changes)

    def to_common_instrument(self) -> CommonInstrument:
        """Build a fresh contract for existing products, compilers and serialization.

        Simple rules use the flat constructor so a date edit moves the coupon
        anchor. Explicit schedules retain their dates. The adapter does no
        pricing and does not cache mutable legacy objects.
        """
        coupon = self.coupon
        if isinstance(coupon, FixedCoupon):
            coupon_terms = dict(coupon_type=CouponType.Fixed, coupon_rate=coupon.rate)
        elif isinstance(coupon, FloatingCoupon):
            coupon_terms = dict(
                coupon_type=coupon.coupon_type,
                coupon_rate=None,
                rate_index=coupon.rate_index,
                spread=coupon.spread,
                index_floor=coupon.index_floor,
                cap=coupon.cap,
                floor=coupon.floor,
            )
        else:
            coupon_terms = dict(coupon_schedule=coupon, rate_index=self.rate_index)

        rule = self.principal.amortization
        if isinstance(rule, Amortization):
            balance_terms = dict(
                amortization=rule.method,
                amort_start=rule.start,
                amort_end=rule.end,
                amortization_term=rule.term,
                principal_frequency=rule.frequency,
            )
        else:
            balance_terms = dict(notional_schedule=rule)

        return CommonInstrument(
            effective=self.effective,
            maturity=self.maturity,
            currency=self.currency,
            notional=self.notional,
            payment_frequency=self.payment_frequency,
            day_count_method=self.day_count_method,
            business_day_convention=self.business_day_convention,
            roll_convention=self.roll_convention,
            direction=self.direction,
            pay_calendar=self.pay_calendar,
            payment_delay=self.payment_delay,
            first_regular_accrual_date=self.first_regular_accrual_date,
            last_regular_accrual_date=self.last_regular_accrual_date,
            principal_exchange=self.principal.exchange,
            reset_frequency=self.observation.reset_frequency if self.has_floating else None,
            fixing_type=self.observation.fixing_type,
            rate_calendar=self.observation.calendar,
            rate_lookback=self.observation.lookback,
            rate_lockout=self.observation.lockout,
            lookback_style=self.observation.lookback_style,
            **coupon_terms,
            **balance_terms,
        )
