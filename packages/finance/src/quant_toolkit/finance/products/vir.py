"""Vanilla interest-rate swaps: a fixed leg against a floating leg.

``FixedFloatSwap`` is any single-currency fixed-versus-floating swap. ``OISSwap`` narrows it to a
floating leg that compounds an overnight index. Both are built from trader terms with
``.receive(...)`` or ``.pay(...)``: the conventions of ``rate_index`` fill in everything else, and
every keyword override is routed to the leg it belongs to. A product stores its two legs, its
direction and its funding identifier; currency, index and fixed rate are read from the legs.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as _replace
from typing import Self

from quant_toolkit.common.object import CommonObject, ValidationResult, serializable
from quant_toolkit.finance.conventions import ConventionRegistry, CurveKey, default_registry
from quant_toolkit.finance.dates import Date, DayCountMethod, Frequency, Term
from quant_toolkit.finance.dates.enums.fixing_type import FixingType
from quant_toolkit.finance.instruments.enums import InstrumentValidationType as Category
from quant_toolkit.finance.instruments.enums import RateKind
from quant_toolkit.finance.instruments.leg import FixedCoupon, FloatingCoupon, Leg, ObservationConvention, Principal
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.resolution.resolver import STDCSA, funding_curve_name, resolve_effective


def _use(override, convention):
    """Explicit override wins; ``None`` means "take the convention"."""
    return override if override is not None else convention


@serializable("FixedFloatSwap")
@dataclass(frozen=True, kw_only=True, repr=False)
class FixedFloatSwap(CommonObject, Priceable):
    """A single-currency swap of a fixed leg against a wholly floating leg.

    Parameters
    ----------
    fixed_leg : Leg
        Wholly fixed. A step-up is allowed; a swaption needs a single rate.
    floating_leg : Leg
        Every period index-linked.
    receive_fixed : bool
        True receives the fixed leg and pays the floating leg.
    funding_id : str
        Discounting convention, e.g. ``"STDCSA"`` for ``USD.STDCSA``.

    Notes
    -----
    Construction validates the legs and their pairing and raises ``ValidationException``
    with paths such as ``floating_leg.coupon.rate_index``. ``legs`` yields the receive leg
    first, the order the pricer compiles them in.
    """

    fixed_leg: Leg
    floating_leg: Leg
    receive_fixed: bool = True
    funding_id: str = STDCSA

    def __post_init__(self) -> None:
        self.validate()

    def _validation_components(self) -> dict[str, object]:
        return {"fixed_leg": self.fixed_leg, "floating_leg": self.floating_leg}

    def _validate_impl(self, result: ValidationResult) -> None:
        fixed, floating = self.fixed_leg, self.floating_leg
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

    # -- what the swap is, read from its legs ---------------------------------------------

    @property
    def currency(self) -> str:
        """Payment currency of both legs."""
        return self.fixed_leg.currency

    @property
    def rate_index(self) -> CurveKey:
        """Projection key of the floating leg."""
        return self.floating_leg.rate_index

    @property
    def index_name(self) -> str:
        """The projection key as text, as the leg pricer resolves curves."""
        return str(self.rate_index)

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

    def __iter__(self):
        """Yield the legs in compile order (receive, pay)."""
        yield self.receive_leg
        yield self.pay_leg

    def with_fixed_coupon(self, rate: float) -> Self:
        """The same swap paying ``rate`` on the whole fixed leg, dated events included."""
        return self.replace(fixed_leg=self.fixed_leg.replace(coupon=FixedCoupon(rate)))

    def replace(self, **changes: object) -> Self:
        """Return a validated copy with the supplied fields changed."""
        return _replace(self, **changes)

    def __repr__(self) -> str:
        side = "rec" if self.receive_fixed else "pay"
        fixed = self.fixed_leg
        rate = f"{fixed.fixed_rate:.3%}" if fixed.is_constant_coupon else "step-up"
        notional = fixed.notional
        size = f"{notional / 1e6:g}mm" if notional >= 1e6 else f"{notional:g}"
        return (
            f"{type(self).__name__}({side} {rate} vs {self.rate_index}, {size} {self.currency}, "
            f"{fixed.effective} -> {fixed.maturity})"
        )

    # -- trader constructors -------------------------------------------------------------

    @classmethod
    def receive(cls, **terms) -> Self:
        """Receive fixed. See :meth:`build` for the terms."""
        return cls.build(receive_fixed=True, **terms)

    @classmethod
    def pay(cls, **terms) -> Self:
        """Pay fixed. See :meth:`build` for the terms."""
        return cls.build(receive_fixed=False, **terms)

    @classmethod
    def build(
        cls,
        *,
        receive_fixed: bool,
        fixed_rate: float,
        notional: float,
        rate_index: str | CurveKey,
        tenor: str = "10Y",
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
        spread: float = 0.0,
        cap: float | None = None,
        floor: float | None = None,
        index_floor: float | None = None,
        rate_lookback: Term | None = None,
        rate_lockout: Term | None = None,
        registry: ConventionRegistry = default_registry,
    ) -> Self:
        """Build a swap from trader terms; the index's conventions fill the rest.

        Parameters
        ----------
        receive_fixed : bool
            Direction. Prefer :meth:`receive` or :meth:`pay`.
        fixed_rate : float
            Annual decimal rate.
        notional : float
            Unsigned amount in the index's currency.
        rate_index : str or CurveKey
            Full projection key, e.g. ``"USD.SOFR.1D"`` or ``"USD.CME-TERM-SOFR.3M"``. The
            currency is the key's.
        tenor : str
            Length when ``maturity`` is omitted.
        effective : Date, Term or None
            A date, an offset from ``as_of`` rolled on the spot calendar, or ``None`` for spot.
        maturity : Date, Term or None
            A date, an offset from the effective date, or ``None`` for ``tenor``.
        as_of : Date, optional
            Trade date, read only when ``effective`` is not a date. Defaults to today.
        fixed_frequency, float_frequency, fixed_day_count, float_day_count, payment_delay
            Leg dating overrides; ``None`` takes the convention.
        reset_frequency, fixing_calendar, fixing_type, rate_lookback, rate_lockout
            Floating-leg observation overrides.
        float_rate_kind : RateKind, optional
            Single fixing, compounded or averaged; defaults to the convention.
        spread, cap, floor, index_floor : float
            Floating coupon shaping.

        Raises
        ------
        ValueError
            If the notional is negative or maturity does not follow effective.
        ValidationException
            If the resulting legs or their pairing are invalid.
        """
        if notional < 0:
            raise ValueError("notional is unsigned; use .pay(...) to pay fixed")
        key = CurveKey.parse(rate_index)
        conv = registry.get(key)
        idx, swp = registry.index(key), conv.swap
        fixed_conv, float_conv = swp.fixed_leg, swp.float_leg

        effective = resolve_effective(effective, as_of, swp.spot_lag, swp.spot_calendar)
        if maturity is None:
            maturity = Term.from_str(tenor)
        if not isinstance(maturity, Date):
            maturity = effective + maturity
        if maturity <= effective:
            raise ValueError(f"maturity {maturity} is not after effective {effective}")

        fixed_leg = Leg(
            effective=effective,
            maturity=maturity,
            currency=key.currency,
            principal=Principal(float(notional)),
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
                spread=spread,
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
        return cls(fixed_leg=fixed_leg, floating_leg=floating_leg, receive_fixed=receive_fixed, funding_id=funding_id)


@serializable("OISSwap")
@dataclass(frozen=True, kw_only=True, repr=False)
class OISSwap(FixedFloatSwap):
    """A fixed leg against an overnight index compounded over each period.

    Construction also checks that the floating leg compounds an overnight index. The
    constructors default the index to ``USD.SOFR.1D``.
    """

    def _validate_impl(self, result: ValidationResult) -> None:
        floating = self.floating_leg
        if not isinstance(floating, Leg) or not isinstance(floating.coupon, FloatingCoupon):
            return
        coupon = floating.coupon
        if isinstance(coupon.rate_index, CurveKey) and not coupon.rate_index.is_overnight:
            result.add_failure(
                "an OIS floating leg projects an overnight index",
                path="floating_leg.coupon.rate_index",
                category=Category.InvalidPairing,
            )
        if coupon.rate_kind is not RateKind.Compounded:
            result.add_failure(
                "an OIS floating leg compounds its fixings",
                path="floating_leg.coupon.rate_kind",
                category=Category.InvalidPairing,
            )

    @classmethod
    def build(cls, *, rate_index: str | CurveKey = "USD.SOFR.1D", **terms) -> Self:
        """As :meth:`FixedFloatSwap.build`, with the overnight index defaulting to ``USD.SOFR.1D``."""
        return super().build(rate_index=rate_index, **terms)
