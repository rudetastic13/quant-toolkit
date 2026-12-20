"""Single-currency fixed versus floating swaps."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import replace as _replace
from typing import Self

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import ConventionRegistry, CurveKey, default_registry
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.dates.enums.fixing_type import FixingType
from quant_toolkit.finance.instruments.conventions import frequency_for_tenor
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category
from quant_toolkit.finance.instruments.enums import RateKind
from quant_toolkit.finance.instruments.leg import (
    CouponEvent,
    CouponSchedule,
    FixedCoupon,
    FloatingCoupon,
    Leg,
    ObservationConvention,
    Principal,
)
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.resolver import STDCSA, funding_curve_name, resolve_effective, resolve_index


def _use[T](override: T | None, convention: T) -> T:
    """Use conventions for omitted terms, preserving explicit zeros."""
    return override if override is not None else convention


@serializable("FixedFloatSwap")
@dataclass(frozen=True, init=False)
class FixedFloatSwap(CommonObject, Priceable):
    """Receive fixed for positive notional, pay fixed for negative notional.

    Rates and spreads are annual decimals. The floating index defaults to USD
    SOFR. Supply a full key or a family and, for term indices, an index tenor.
    Dates default to spot and ten years from effective. A Term effective is
    relative to as_of, a Term maturity is relative to effective.

    For custom schedules pass fixed_leg, floating_leg and receive_fixed instead
    of trader terms. Only the resolved legs, direction and funding are stored.
    """

    fixed_leg: Leg
    floating_leg: Leg
    receive_fixed: bool
    funding_id: str

    def __init__(
        self,
        *,
        notional: float | None = None,
        fixed_rate: float | None = None,
        rate_index: str | CurveKey | None = None,
        currency: str | None = None,
        index_tenor: str | Term | None = None,
        tenor: str | None = None,
        effective: Date | Term | None = None,
        maturity: Date | Term | None = None,
        as_of: Date | None = None,
        funding_id: str = STDCSA,
        fixed_frequency: Frequency | None = None,
        float_frequency: Frequency | None = None,
        fixed_day_count: DayCountMethod | None = None,
        float_day_count: DayCountMethod | None = None,
        payment_delay: Term | None = None,
        reset_frequency: Frequency | None = None,
        fixing_calendar: str | None = None,
        fixing_type: FixingType | None = None,
        float_rate_kind: RateKind | None = None,
        spread: float | None = None,
        cap: float | None = None,
        floor: float | None = None,
        index_floor: float | None = None,
        rate_lookback: Term | None = None,
        rate_lockout: Term | None = None,
        registry: ConventionRegistry = default_registry,
        fixed_leg: Leg | None = None,
        floating_leg: Leg | None = None,
        receive_fixed: bool | None = None,
    ) -> None:
        if fixed_leg is not None or floating_leg is not None or receive_fixed is not None:
            economics = (notional, fixed_rate, rate_index, currency, index_tenor)
            coupon = (float_rate_kind, spread, cap, floor, index_floor, rate_lookback, rate_lockout)
            dates = (tenor, effective, maturity, as_of, fixed_frequency, float_frequency, payment_delay)
            accrual = (fixed_day_count, float_day_count, reset_frequency, fixing_calendar, fixing_type)
            if any(value is not None for value in (*economics, *dates, *accrual, *coupon)):
                raise TypeError("supply either resolved legs or swap terms")
            receive_fixed = _use(receive_fixed, True)
        else:
            if notional is None or fixed_rate is None:
                raise TypeError("a swap requires notional and fixed_rate")
            if isinstance(notional, bool):
                raise TypeError("notional must be a number")
            receive_fixed = bool(notional >= 0)
            key, idx = resolve_index(_use(rate_index, "SOFR"), currency, index_tenor, registry)
            conv = registry.get(key)
            swp = conv.swap
            fixed_conv, float_conv = swp.fixed_leg, swp.float_leg

            effective = resolve_effective(effective, as_of, swp.spot_lag, swp.spot_calendar)
            if maturity is None:
                maturity = Term.from_str(_use(tenor, "10Y"))
            if not isinstance(maturity, Date):
                maturity = effective + maturity
            fixed_leg = Leg(
                effective=effective,
                maturity=maturity,
                currency=key.currency,
                principal=Principal(abs(float(notional))),
                payment_frequency=_use(fixed_frequency, fixed_conv.payment_frequency),
                day_count_method=_use(fixed_day_count, fixed_conv.day_count_method),
                business_day_convention=fixed_conv.business_day_convention,
                roll_convention=fixed_conv.roll_convention,
                pay_calendar=fixed_conv.pay_calendar,
                payment_delay=_use(payment_delay, fixed_conv.payment_delay),
                coupon=FixedCoupon(fixed_rate),
            )
            floating_leg = fixed_leg.replace(  # shares the principal, dates and currency
                payment_frequency=_use(float_frequency, conv.float_leg_payment_frequency(idx)),
                day_count_method=_use(float_day_count, conv.float_leg_day_count),
                business_day_convention=float_conv.business_day_convention,
                roll_convention=float_conv.roll_convention,
                pay_calendar=float_conv.pay_calendar,
                payment_delay=_use(payment_delay, float_conv.payment_delay),
                coupon=FloatingCoupon(
                    key,
                    rate_kind=_use(float_rate_kind, float_conv.coupon_type.rate_kind),
                    spread=_use(spread, 0.0),
                    cap=cap,
                    floor=floor,
                    index_floor=index_floor,
                ),
                observation=ObservationConvention(
                    reset_frequency=_use(reset_frequency, conv.float_leg_reset_frequency(idx)),
                    fixing_type=_use(fixing_type, idx.family.fixing_type),
                    calendar=_use(fixing_calendar, idx.family.fixing_calendar),
                    lookback=_use(rate_lookback, float_conv.rate_lookback),
                    lockout=_use(rate_lockout, float_conv.rate_lockout),
                ),
            )
        object.__setattr__(self, "fixed_leg", fixed_leg)
        object.__setattr__(self, "floating_leg", floating_leg)
        object.__setattr__(self, "receive_fixed", receive_fixed)
        object.__setattr__(self, "funding_id", funding_id)
        self.validate()

    def _validation_components(self) -> dict[str, object]:
        return {"fixed_leg": self.fixed_leg, "floating_leg": self.floating_leg}

    def _validate_impl(self, result: ValidationResult) -> None:
        fixed, floating = self.fixed_leg, self.floating_leg
        for name, leg in (("fixed_leg", fixed), ("floating_leg", floating)):
            if not isinstance(leg, Leg):
                result.add_failure("expected a Leg", path=name, category=Category.InvalidPairing)
        if isinstance(fixed, Leg) and not fixed.is_fixed:
            result.add_failure(
                "the fixed leg must be wholly fixed", path="fixed_leg.coupon", category=Category.InvalidPairing
            )
        if isinstance(floating, Leg) and not floating.is_floating:
            result.add_failure(
                "the floating leg must be index-linked in every period",
                path="floating_leg.coupon",
                category=Category.InvalidPairing,
            )
        if isinstance(floating, Leg) and isinstance(floating.observation, ObservationConvention):
            key = floating.rate_index
            # The schedule currently projects over the entire reset interval.
            if isinstance(key, CurveKey) and key.is_projection and not key.is_overnight:
                reset = floating.observation.reset_frequency
                cadence = floating.payment_frequency if reset is None else reset
                try:
                    matches = cadence == frequency_for_tenor(key.tenor)
                except ValueError:
                    matches = False
                if not matches:
                    result.add_failure(
                        "term index projection requires a reset frequency matching the index tenor",
                        path="floating_leg.observation.reset_frequency",
                        category=Category.InvalidProjection,
                    )
        if isinstance(fixed, Leg) and isinstance(floating, Leg) and fixed.currency != floating.currency:
            result.add_failure(
                "both legs must pay the same currency", path="floating_leg.currency", category=Category.InvalidPairing
            )
        if not isinstance(self.receive_fixed, bool):
            result.add_failure("receive_fixed must be a bool", path="receive_fixed", category=Category.InvalidPairing)
        if isinstance(fixed, Leg) and isinstance(fixed.currency, str):
            try:
                funding_curve_name(fixed.currency, self.funding_id)
            except (TypeError, ValueError) as exc:
                result.add_failure(str(exc), path="funding_id")

    @property
    def currency(self) -> str:
        """Payment currency of both legs."""
        return self.fixed_leg.currency

    @property
    def rate_index(self) -> CurveKey:
        """Projection key of the floating leg."""
        return self.floating_leg.rate_index

    @property
    def notional(self) -> float:
        """Signed opening balance of the fixed leg."""
        return self.fixed_leg.notional if self.receive_fixed else -self.fixed_leg.notional

    @property
    def fixed_rate(self) -> float:
        """The single fixed rate. Raises ``ValueError`` on a step-up."""
        return self.fixed_leg.fixed_rate

    @property
    def payer(self) -> bool:
        """True when paying fixed."""
        return not self.receive_fixed

    @property
    def receive_leg(self) -> Leg:
        return self.fixed_leg if self.receive_fixed else self.floating_leg

    @property
    def pay_leg(self) -> Leg:
        return self.floating_leg if self.receive_fixed else self.fixed_leg

    @property
    def legs(self) -> tuple[tuple[Leg, float], ...]:
        """Signed legs in compile order: receive (+1), then pay (-1)."""
        return ((self.receive_leg, 1.0), (self.pay_leg, -1.0))

    def __iter__(self) -> Iterator[Leg]:
        """Yield the legs in compile order (receive, pay)."""
        yield self.receive_leg
        yield self.pay_leg

    def with_fixed_coupon(self, rate: float) -> Self:
        """The same swap paying ``rate`` on the whole fixed leg, dated events included."""
        return self.replace(fixed_leg=self.fixed_leg.replace(coupon=FixedCoupon(rate)))

    def replace(self, **changes: object) -> Self:
        """Return a validated copy with the supplied fields changed."""
        return _replace(self, **changes)


@serializable("OISSwap")
class OISSwap(FixedFloatSwap):
    """Fixed against compounded overnight fixings, including dated spreads."""

    def _validate_impl(self, result: ValidationResult) -> None:
        if not isinstance(self.floating_leg, Leg):
            return
        coupon = self.floating_leg.coupon
        if isinstance(coupon, CouponSchedule):
            if isinstance(coupon.events, (tuple, list)):
                for i, event in enumerate(coupon.events):
                    if isinstance(event, CouponEvent):
                        self._check_overnight(event.coupon, f"floating_leg.coupon.events[{i}].coupon", result)
        else:
            self._check_overnight(coupon, "floating_leg.coupon", result)

    @staticmethod
    def _check_overnight(coupon: object, path: str, result: ValidationResult) -> None:
        if not isinstance(coupon, FloatingCoupon):
            return
        if isinstance(coupon.rate_index, CurveKey) and not coupon.rate_index.is_overnight:
            result.add_failure(
                "expected an overnight index", path=f"{path}.rate_index", category=Category.InvalidPairing
            )
        if coupon.rate_kind is not RateKind.Compounded:
            result.add_failure("expected compounding", path=f"{path}.rate_kind", category=Category.InvalidPairing)
