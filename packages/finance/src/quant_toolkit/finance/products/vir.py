"""Single-currency fixed/float and basis swaps."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import replace as _replace
from typing import Self

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import ConventionRegistry, CurveKey, RateIndex, default_registry
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.dates.enums.fixing_type import FixingType
from quant_toolkit.finance.instruments.conventions import FixedLegConventions, FloatLegConventions, frequency_for_tenor
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category
from quant_toolkit.finance.instruments.enums import MarginTreatment, RateKind
from quant_toolkit.finance.instruments.leg import (
    PaymentConvention,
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


def _payment_convention(
    terms: FixedLegConventions | FloatLegConventions,
    frequency: Frequency,
    day_count: DayCountMethod,
    delay: Term | None = None,
) -> PaymentConvention:
    """Resolve market defaults after applying any index tenor and day count rules."""
    return PaymentConvention(
        payment_frequency=frequency,
        day_count_method=day_count,
        bdc_accrual=terms.business_day_convention,
        roll_convention=terms.roll_convention,
        accrual_calendar=_use(terms.accrual_calendar, terms.pay_calendar),
        bdc_pay=terms.bdc_pay,
        direction=terms.direction,
        payment_calendar=terms.pay_calendar,
        payment_delay=_use(delay, terms.payment_delay),
    )


def _validate_term_reset(leg: Leg, path: str, result: ValidationResult) -> None:
    """A term fixing currently projects over the entire reset interval."""
    key = leg.rate_index
    if not isinstance(key, CurveKey) or not key.is_projection or key.is_overnight:
        return
    if not isinstance(leg.observation, ObservationConvention) or not isinstance(leg.payment, PaymentConvention):
        return
    try:
        matches = _use(leg.observation.reset_frequency, leg.payment_frequency) == frequency_for_tenor(key.tenor)
    except ValueError:
        matches = False
    if not matches:
        result.add_failure(
            "term index projection requires a reset frequency matching the index tenor",
            path=f"{path}.observation.reset_frequency",
            category=Category.InvalidProjection,
        )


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
                payment=_payment_convention(
                    fixed_conv,
                    _use(fixed_frequency, fixed_conv.payment_frequency),
                    _use(fixed_day_count, fixed_conv.day_count_method),
                    payment_delay,
                ),
                coupon=FixedCoupon(fixed_rate),
            )
            floating_leg = fixed_leg.replace(  # shares the principal, dates and currency
                payment=_payment_convention(
                    float_conv,
                    _use(float_frequency, conv.float_leg_payment_frequency(idx)),
                    _use(float_day_count, conv.float_leg_day_count),
                    payment_delay,
                ),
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
        if isinstance(floating, Leg):
            _validate_term_reset(floating, "floating_leg", result)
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


@serializable("BasisSwap")
@dataclass(frozen=True, init=False)
class BasisSwap(CommonObject, Priceable):
    """Exchange two floating rates in one currency.

    A positive notional receives ``receive_index`` and pays ``pay_index``.
    For two tenors of the same family the shorter tenor carries the spread.
    Otherwise the default is the pay index. Set ``spread_on`` to "receive"
    or "pay" to specify the quote convention. Spreads are annual decimals
    added after compounding.
    Negative notional reverses both cashflows, keeping the spread on its index.
    The receive index supplies the spot convention for the shared start date.
    """

    receive_leg: Leg
    pay_leg: Leg
    spread_on: str
    funding_id: str

    def __init__(
        self,
        *,
        receive_index: str | CurveKey | None = None,
        pay_index: str | CurveKey | None = None,
        notional: float | None = None,
        spread: float | None = None,
        spread_on: str | None = None,
        tenor: str | None = None,
        effective: Date | Term | None = None,
        maturity: Date | Term | None = None,
        as_of: Date | None = None,
        currency: str | None = None,
        funding_id: str = STDCSA,
        registry: ConventionRegistry = default_registry,
        receive_leg: Leg | None = None,
        pay_leg: Leg | None = None,
    ) -> None:
        if spread_on not in (None, "receive", "pay"):
            raise ValueError("spread_on must be 'receive' or 'pay'")
        if receive_leg is not None or pay_leg is not None:
            terms = (receive_index, pay_index, notional, spread, tenor, effective, maturity, as_of, currency)
            if any(value is not None for value in terms):
                raise TypeError("supply either resolved legs or basis swap terms")
            spread_on = _use(spread_on, "pay")
        else:
            if receive_index is None or pay_index is None or notional is None or isinstance(notional, bool):
                raise TypeError("a basis swap requires receive_index, pay_index and a numeric notional")
            receive_key, receive = resolve_index(receive_index, currency, registry=registry)
            pay_key, pay = resolve_index(pay_index, receive_key.currency, registry=registry)
            if spread_on is None:
                spread_on = "pay"
                if receive_key.name == pay_key.name:
                    if frequency_for_tenor(receive.tenor) < frequency_for_tenor(pay.tenor):
                        spread_on = "receive"
            swap = registry.get(receive_key).swap
            start = resolve_effective(effective, as_of, swap.spot_lag, swap.spot_calendar)
            if maturity is None:
                maturity = Term.from_str(_use(tenor, "10Y"))
            end = maturity if isinstance(maturity, Date) else start + maturity
            principal = Principal(abs(notional))

            def floating(key: CurveKey, index: RateIndex, side: str) -> Leg:
                conv = registry.get(key)
                terms = conv.swap.float_leg
                kind = terms.coupon_type.rate_kind
                margin = MarginTreatment.Exclusive if kind.needs_observation_grid else MarginTreatment.Inclusive
                return Leg(
                    effective=start,
                    maturity=end,
                    currency=key.currency,
                    principal=principal,
                    payment=_payment_convention(
                        terms,
                        conv.float_leg_payment_frequency(index),
                        conv.float_leg_day_count,
                    ),
                    coupon=FloatingCoupon(
                        key,
                        rate_kind=kind,
                        margin_treatment=margin,
                        spread=_use(spread, 0.0) if spread_on == side else 0.0,
                    ),
                    observation=ObservationConvention(
                        reset_frequency=conv.float_leg_reset_frequency(index),
                        fixing_type=index.family.fixing_type,
                        calendar=index.family.fixing_calendar,
                        lookback=terms.rate_lookback,
                        lockout=terms.rate_lockout,
                    ),
                )

            receive_leg = floating(receive_key, receive, "receive")
            pay_leg = floating(pay_key, pay, "pay")
            if notional < 0:
                receive_leg, pay_leg = pay_leg, receive_leg
                spread_on = "receive" if spread_on == "pay" else "pay"
        object.__setattr__(self, "receive_leg", receive_leg)
        object.__setattr__(self, "pay_leg", pay_leg)
        object.__setattr__(self, "spread_on", spread_on)
        object.__setattr__(self, "funding_id", funding_id)
        self.validate()

    @property
    def currency(self) -> str:
        """Settlement currency of both legs."""
        return self.receive_leg.currency

    @property
    def legs(self) -> tuple[tuple[Leg, float], ...]:
        """Signed receive and pay legs in compile order."""
        return ((self.receive_leg, 1.0), (self.pay_leg, -1.0))

    def _validation_components(self) -> dict[str, object]:
        return {"receive_leg": self.receive_leg, "pay_leg": self.pay_leg}

    def _validate_impl(self, result: ValidationResult) -> None:
        for side, leg in (("receive", self.receive_leg), ("pay", self.pay_leg)):
            if not isinstance(leg, Leg) or not isinstance(leg.coupon, FloatingCoupon):
                result.add_failure("expected a floating leg", path=f"{side}_leg")
                continue
            _validate_term_reset(leg, f"{side}_leg", result)
            coupon = leg.coupon
            if side != self.spread_on:
                if coupon.spread != 0:
                    result.add_failure("only the selected leg can carry a spread", path=f"{side}_leg.coupon.spread")
                continue
            compounded = coupon.rate_kind in (RateKind.Averaged, RateKind.Compounded)
            if compounded and coupon.margin_treatment != MarginTreatment.Exclusive:
                result.add_failure("add the spread after combining fixings", path=f"{side}_leg.coupon.margin_treatment")
            if coupon.cap is not None or coupon.floor is not None:
                result.add_failure("a cap or floor makes the spread nonlinear", path=f"{side}_leg.coupon")
        if isinstance(self.receive_leg, Leg) and isinstance(self.pay_leg, Leg):
            if self.currency != self.pay_leg.currency:
                result.add_failure("both legs must pay the same currency", path="pay_leg.currency")
            if self.receive_leg.rate_index == self.pay_leg.rate_index:
                result.add_failure("basis swap indices must differ", path="pay_leg.coupon.rate_index")
            try:
                funding_curve_name(self.currency, self.funding_id)
            except (TypeError, ValueError) as exc:
                result.add_failure(str(exc), path="funding_id")
