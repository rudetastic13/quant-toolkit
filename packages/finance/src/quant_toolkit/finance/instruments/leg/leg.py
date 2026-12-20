"""Unsigned leg terms and cross-component validation before schedule generation."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Self

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import CurveKey
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Direction, Frequency, Roll, Term
from quant_toolkit.finance.instruments.enums import RateKind
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category

from .amortization import Amortization
from .coupon import Coupon, FixedCoupon, FloatingCoupon
from .observation import ObservationConvention
from .principal import Principal
from .schedules import CouponEvent, CouponSchedule, NotionalEvent, NotionalSchedule


@serializable("Leg")
@dataclass(frozen=True, kw_only=True)
class Leg(CommonObject):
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
    Call validate() on the assembled leg or collect it in a product validation.
    Construction and replacement defer checks. Dates and terms are shared
    by reference and must be treated as read-only.
    Payment grid alignment belongs to compilation: products validate their legs,
    and ``leg_spec`` checks dated events against the generated accrual grid.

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
    coupon: Coupon | CouponSchedule
    observation: ObservationConvention = ObservationConvention()
    business_day_convention: BDC = BDC.NoAdjustment
    roll_convention: Roll = Roll.Empty
    direction: Direction = Direction.Forward
    pay_calendar: str = "no_holidays"
    payment_delay: Term | None = None
    first_regular_accrual_date: Date | None = None
    last_regular_accrual_date: Date | None = None

    def _validation_components(self) -> dict[str, object]:
        return {"coupon": self.coupon, "principal": self.principal, "observation": self.observation}

    def _validate_impl(self, result: ValidationResult) -> None:
        self._validate_dates(result)
        if not isinstance(self.currency, str) or not self.currency.strip():
            result.add_failure("currency is required", path="currency")
        if not isinstance(self.day_count_method, DayCountMethod) or self.day_count_method is DayCountMethod.Unused:
            result.add_failure(
                "a day count method is required", path="day_count_method", category=Category.InvalidSchedule
            )
        if not isinstance(self.payment_frequency, Frequency):
            result.add_failure(
                "a payment frequency is required", path="payment_frequency", category=Category.InvalidSchedule
            )
        if not isinstance(self.business_day_convention, BDC):
            result.add_failure(
                "expected a business day convention", path="business_day_convention", category=Category.InvalidSchedule
            )
        if not isinstance(self.roll_convention, Roll):
            result.add_failure("expected a roll convention", path="roll_convention", category=Category.InvalidSchedule)
        if not isinstance(self.direction, Direction):
            result.add_failure("expected a schedule direction", path="direction", category=Category.InvalidSchedule)
        if not isinstance(self.pay_calendar, str) or not self.pay_calendar.strip():
            result.add_failure(
                "pay_calendar must name a calendar", path="pay_calendar", category=Category.InvalidSchedule
            )
        delay = self.payment_delay
        if delay is not None and (not isinstance(delay, Term) or delay.shape or delay.term_length < 0):
            result.add_failure(
                "payment_delay must be a nonnegative scalar Term",
                path="payment_delay",
                category=Category.InvalidSchedule,
            )

        if not isinstance(self.observation, ObservationConvention):
            result.add_failure(
                "expected an ObservationConvention", path="observation", category=Category.InvalidProjection
            )
        if isinstance(self.coupon, (Coupon, CouponSchedule)):
            self._validate_coupon(result)
        else:
            result.add_failure(
                "expected a FixedCoupon, FloatingCoupon or CouponSchedule",
                path="coupon",
                category=Category.InvalidCoupon,
            )
        if isinstance(self.principal, Principal):
            self._validate_balances(result)
        else:
            result.add_failure("expected a Principal", path="principal", category=Category.InvalidPrincipal)

    def _validate_dates(self, result: ValidationResult) -> None:
        """Check each boundary independently, comparing only available dates."""
        start, end = self.effective, self.maturity
        if not isinstance(start, Date):
            result.add_failure("effective must be a Date", path="effective", category=Category.InvalidSchedule)
        if not isinstance(end, Date):
            result.add_failure("maturity must be a Date", path="maturity", category=Category.InvalidSchedule)
        if isinstance(start, Date) and isinstance(end, Date) and start >= end:
            result.add_failure("maturity must be after effective", path="maturity", category=Category.InvalidSchedule)
        first, last = self.first_regular_accrual_date, self.last_regular_accrual_date
        if first is not None and (
            not isinstance(first, Date)
            or (isinstance(start, Date) and first < start)
            or (isinstance(end, Date) and first >= end)
        ):
            result.add_failure(
                "first regular accrual date must fall within the leg",
                path="first_regular_accrual_date",
                category=Category.InvalidSchedule,
            )
        if last is not None and (
            not isinstance(last, Date)
            or (isinstance(start, Date) and last <= start)
            or (isinstance(end, Date) and last > end)
        ):
            result.add_failure(
                "last regular accrual date must fall within the leg",
                path="last_regular_accrual_date",
                category=Category.InvalidSchedule,
            )
        if isinstance(first, Date) and isinstance(last, Date) and first > last:
            result.add_failure(
                "first regular accrual date cannot follow the last",
                path="first_regular_accrual_date",
                category=Category.InvalidSchedule,
            )

    def _validate_coupon(self, result: ValidationResult) -> None:
        """Check coverage and reset cadence even when other coupon terms are invalid."""
        coupon = self.coupon
        if isinstance(coupon, FixedCoupon):
            return
        if isinstance(coupon, FloatingCoupon):
            self._validate_index_currency(result, coupon.rate_index, "coupon.rate_index")
            self._validate_projection(result, coupon.rate_index, coupon.rate_kind)
        elif isinstance(coupon.events, (tuple, list)):
            key = None
            kind = None
            for index, event in enumerate(coupon.events):
                if not isinstance(event, CouponEvent):
                    continue
                if isinstance(event.start_date, Date):
                    if index == 0 and isinstance(self.effective, Date) and event.start_date > self.effective:
                        result.add_failure(
                            "coupon events must cover the effective date",
                            path="coupon.events[0].start_date",
                            category=Category.InvalidSchedule,
                        )
                    if isinstance(self.maturity, Date) and event.start_date >= self.maturity:
                        result.add_failure(
                            "coupon event must precede maturity",
                            path=f"coupon.events[{index}].start_date",
                            category=Category.InvalidSchedule,
                        )
                rule = event.coupon
                if isinstance(rule, FloatingCoupon):
                    if isinstance(rule.rate_index, CurveKey) and rule.rate_index.is_projection:
                        label = f"coupon.events[{index}].coupon.rate_index"
                        self._validate_index_currency(result, rule.rate_index, label)
                        if key is None:
                            key = rule.rate_index
                        elif rule.rate_index != key:
                            result.add_failure(
                                "scheduled floating coupons must name a single rate_index",
                                path=label,
                                category=Category.InvalidProjection,
                            )
                    if isinstance(rule.rate_kind, RateKind) and (kind is None or rule.rate_kind.needs_observation_grid):
                        kind = rule.rate_kind
            if key is not None or kind is not None:
                self._validate_projection(result, key, kind)

    def _validate_index_currency(self, result: ValidationResult, key: CurveKey, path: str) -> None:
        """Identify the particular event whose index uses the wrong currency."""
        if (
            isinstance(key, CurveKey)
            and isinstance(self.currency, str)
            and self.currency
            and key.currency != self.currency
        ):
            result.add_failure(
                "rate_index currency must match the leg currency", path=path, category=Category.InvalidProjection
            )

    def _validate_projection(self, result: ValidationResult, key: CurveKey | None, kind: RateKind | None) -> None:
        """Check observation cadence against the leg and projection tenor."""
        if not isinstance(self.observation, ObservationConvention) or not isinstance(kind, RateKind):
            return
        reset = self.observation.reset_frequency
        payment = self.payment_frequency
        if kind.needs_observation_grid:
            if reset is None or reset is Frequency.Once:
                result.add_failure(
                    "averaged and compounded coupons require an explicit reset_frequency",
                    path="observation.reset_frequency",
                    category=Category.InvalidProjection,
                )
            elif isinstance(reset, Frequency):
                if isinstance(key, CurveKey) and key.is_overnight and reset is not Frequency.Daily:
                    result.add_failure(
                        "overnight aggregation requires a daily reset_frequency",
                        path="observation.reset_frequency",
                        category=Category.InvalidProjection,
                    )
                if isinstance(payment, Frequency) and payment is not Frequency.Once and reset > payment:
                    result.add_failure(
                        "reset_frequency cannot be slower than the payment frequency",
                        path="observation.reset_frequency",
                        category=Category.InvalidProjection,
                    )
        elif (
            kind is RateKind.Float
            and isinstance(reset, Frequency)
            and reset is not Frequency.Once
            and isinstance(payment, Frequency)
            and (payment is Frequency.Once or reset < payment)
        ):
            result.add_failure(
                "single-fixing coupons cannot reset faster than the payment frequency",
                path="observation.reset_frequency",
                category=Category.InvalidProjection,
            )

    def _validate_balances(self, result: ValidationResult) -> None:
        """Check dated balances and generated principal terms against the leg."""
        rule = self.principal.amortization
        if (
            isinstance(rule, NotionalSchedule)
            and isinstance(rule.events, (tuple, list))
            and isinstance(self.maturity, Date)
        ):
            for index, event in enumerate(rule.events):
                if (
                    isinstance(event, NotionalEvent)
                    and isinstance(event.start_date, Date)
                    and event.start_date >= self.maturity
                ):
                    result.add_failure(
                        "balance change must precede maturity",
                        path=f"principal.amortization.events[{index}].start_date",
                        category=Category.InvalidSchedule,
                    )
        elif isinstance(rule, Amortization):
            if isinstance(rule.start, Date) and (
                (isinstance(self.effective, Date) and rule.start < self.effective)
                or (isinstance(self.maturity, Date) and rule.start >= self.maturity)
            ):
                result.add_failure(
                    "amortization start must lie inside the leg",
                    path="principal.amortization.start",
                    category=Category.InvalidPrincipal,
                )
            if isinstance(rule.end, Date) and (
                (isinstance(self.effective, Date) and rule.end <= self.effective)
                or (isinstance(self.maturity, Date) and rule.end > self.maturity)
            ):
                result.add_failure(
                    "amortization end must lie inside the leg",
                    path="principal.amortization.end",
                    category=Category.InvalidPrincipal,
                )
            if (
                isinstance(rule.frequency, Frequency)
                and isinstance(self.payment_frequency, Frequency)
                and rule.frequency < self.payment_frequency
            ):
                result.add_failure(
                    "principal frequency is faster than payment frequency",
                    path="principal.amortization.frequency",
                    category=Category.InvalidPrincipal,
                )

    @property
    def notional(self) -> float:
        """Opening amount in the leg's payment currency."""
        return self.principal.notional

    def _scheduled_coupons(self) -> Iterator[Coupon]:
        """Inspect available rules while validation reports malformed events separately."""
        if isinstance(self.coupon, CouponSchedule) and isinstance(self.coupon.events, (tuple, list)):
            for event in self.coupon.events:
                if isinstance(event, CouponEvent):
                    yield event.coupon

    @property
    def rate_index(self) -> CurveKey | None:
        """First projection key, or None on a wholly fixed leg."""
        if isinstance(self.coupon, FloatingCoupon):
            return self.coupon.rate_index
        if isinstance(self.coupon, CouponSchedule):
            for rule in self._scheduled_coupons():
                if isinstance(rule, FloatingCoupon):
                    return rule.rate_index
        return None

    @property
    def is_fixed(self) -> bool:
        """Whether every period has a fixed coupon, including a fixed step-up."""
        return not self.has_floating

    @property
    def has_floating(self) -> bool:
        """Whether any period needs projection, including a fixed-to-floating switch."""
        if isinstance(self.coupon, CouponSchedule):
            return any(isinstance(rule, FloatingCoupon) for rule in self._scheduled_coupons())
        return isinstance(self.coupon, FloatingCoupon)

    @property
    def is_floating(self) -> bool:
        """Whether every period has an index-linked coupon."""
        if isinstance(self.coupon, CouponSchedule):
            return all(isinstance(rule, FloatingCoupon) for rule in self._scheduled_coupons())
        return isinstance(self.coupon, FloatingCoupon)

    @property
    def is_mixed(self) -> bool:
        """Whether both fixed and index-linked periods occur."""
        return self.has_floating and not self.is_floating

    def _constant_rate(self) -> float | None:
        """Return the common fixed rate across the leg, including repeated equal events."""
        if isinstance(self.coupon, FixedCoupon):
            return self.coupon.rate
        if isinstance(self.coupon, CouponSchedule):
            rules = self._scheduled_coupons()
            first = next(rules, None)
            if isinstance(first, FixedCoupon) and all(
                isinstance(rule, FixedCoupon) and rule.rate == first.rate for rule in rules
            ):
                return first.rate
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
        """Return a copy with the supplied terms. Validate when composition is complete."""
        return replace(self, **changes)
