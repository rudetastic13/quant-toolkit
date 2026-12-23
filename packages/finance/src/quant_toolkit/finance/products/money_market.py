"""Single-period deposits and forward rate agreements."""

from dataclasses import InitVar, dataclass, field

from quant_toolkit.common.object import CommonObject, serializable, upgrade
from quant_toolkit.finance.conventions import ConventionRegistry, CurveKey, default_registry
from quant_toolkit.finance.dates import BDC, Date, DayCountMethod, Frequency, Term, add_term
from quant_toolkit.finance.instruments.conventions import MarketConventions
from quant_toolkit.finance.instruments.enums import PrincipalExchange
from quant_toolkit.finance.instruments.leg import PaymentConvention, FixedCoupon, FloatingCoupon, Leg, Principal
from quant_toolkit.finance.instruments.priceable import Priceable
from quant_toolkit.finance.instruments.resolver import (
    STDCSA,
    funding_curve_name,
    resolve_effective,
    resolve_index,
    roll_spot,
)


@dataclass(frozen=True, kw_only=True)
class _MoneyMarket(CommonObject, Priceable):
    """Resolved dates and a fixed coupon shared by deposits and FRAs."""

    rate: float
    notional: float = 1.0
    rate_index: str | CurveKey = "SOFR"
    currency: str | None = None
    funding_id: str = STDCSA
    effective: Date | Term | None = None
    maturity: Date | Term | None = None
    day_count_method: DayCountMethod | None = None
    as_of: InitVar[Date | None] = None
    registry: InitVar[ConventionRegistry] = default_registry
    index_tenor: InitVar[str | Term | None] = None
    legs: tuple[tuple[Leg, float], ...] = field(init=False, repr=False, compare=False)

    def _conventions(
        self,
        registry: ConventionRegistry,
        index_tenor: str | Term | None,
    ) -> tuple[CurveKey, MarketConventions | None]:
        """Explicit dates, projection key and day count need no registry on reload."""
        if (
            isinstance(self.effective, Date)
            and isinstance(self.maturity, Date)
            and self.day_count_method is not None
            and index_tenor is None
            and (isinstance(self.rate_index, CurveKey) or "." in self.rate_index)
        ):
            key = CurveKey.parse(self.rate_index)
            if not key.is_projection or (self.currency is not None and self.currency.strip().upper() != key.currency):
                raise ValueError("expected a projection key in the product currency")
            return key, None
        key, _ = resolve_index(self.rate_index, self.currency, index_tenor, registry)
        return key, registry.get(key)

    def _fixed_leg(
        self, key: CurveKey, effective: Date, maturity: Date, day_count: DayCountMethod, exchange: PrincipalExchange
    ) -> Leg:
        """Store the resolved terms and build one coupon over the adjusted dates."""
        if maturity <= effective:
            raise ValueError("maturity must follow effective")
        funding_curve_name(key.currency, self.funding_id)
        object.__setattr__(self, "currency", key.currency)
        object.__setattr__(self, "rate_index", key)
        object.__setattr__(self, "effective", effective)
        object.__setattr__(self, "maturity", maturity)
        object.__setattr__(self, "day_count_method", day_count)
        return Leg(
            effective=effective,
            maturity=maturity,
            currency=key.currency,
            principal=Principal(abs(self.notional), exchange=exchange),
            payment=PaymentConvention(
                payment_frequency=Frequency.Once,
                day_count_method=day_count,
                bdc_accrual=BDC.NoAdjustment,
            ),
            coupon=FixedCoupon(self.rate),
        )

    def _validation_components(self) -> dict[str, Leg]:
        return {f"legs[{i}]": leg for i, (leg, _) in enumerate(self.legs)}


@serializable("Deposit", version=2)
@dataclass(frozen=True, kw_only=True)
class Deposit(_MoneyMarket):
    """Lend positive notional at a simple annual rate for a tenor from spot."""

    tenor: InitVar[str | None] = None

    def __post_init__(
        self, as_of: Date | None, registry: ConventionRegistry, index_tenor: str | Term | None, tenor: str | None
    ) -> None:
        key, conventions = self._conventions(registry, index_tenor)
        effective, maturity, day_count = self.effective, self.maturity, self.day_count_method
        if tenor is not None and maturity is not None:
            raise ValueError("supply either tenor or maturity")
        if conventions is not None:
            terms = conventions.deposit
            if day_count is None:
                day_count = conventions.deposit_day_count
            effective = resolve_effective(effective, as_of, terms.spot_lag, terms.calendar)
            if maturity is None:
                if tenor is None:
                    raise ValueError("a deposit needs a maturity or a tenor")
                maturity = Term.from_str(tenor)
            if isinstance(maturity, Term):
                maturity = Date.from_numpy(
                    add_term(effective.to_numpy(), maturity, terms.business_day_convention, terms.calendar)
                )
        fixed = self._fixed_leg(key, effective, maturity, day_count, PrincipalExchange.Both)
        object.__setattr__(self, "legs", ((fixed, 1.0 if self.notional >= 0 else -1.0),))
        self.validate()


@serializable("Fra", version=2)
@dataclass(frozen=True, kw_only=True)
class Fra(_MoneyMarket):
    """Receive fixed on positive notional. Both start and end run from spot."""

    start: InitVar[str | None] = None
    end: InitVar[str | None] = None

    def __post_init__(
        self,
        as_of: Date | None,
        registry: ConventionRegistry,
        index_tenor: str | Term | None,
        start: str | None,
        end: str | None,
    ) -> None:
        key, conventions = self._conventions(registry, index_tenor)
        effective, maturity, day_count = self.effective, self.maturity, self.day_count_method
        if (effective is None) == (start is None) or (maturity is None) == (end is None):
            raise ValueError("supply one of start or effective and one of end or maturity")
        if conventions is not None:
            terms = conventions.fra
            bdc, cal = terms.business_day_convention, terms.calendar
            if day_count is None:
                day_count = conventions.fra_day_count
            if start is not None or end is not None:
                spot = roll_spot(as_of if as_of is not None else Date.today(), terms.spot_lag, cal)
                if start is not None:
                    effective = Date.from_numpy(add_term(spot.to_numpy(), Term.from_str(start), bdc, cal))
                if end is not None:
                    maturity = Date.from_numpy(add_term(spot.to_numpy(), Term.from_str(end), bdc, cal))
            effective = resolve_effective(effective, as_of, terms.spot_lag, cal)
            if isinstance(maturity, Term):
                maturity = Date.from_numpy(add_term(effective.to_numpy(), maturity, bdc, cal))
        fixed = self._fixed_leg(key, effective, maturity, day_count, PrincipalExchange.Unused)
        floating = fixed.replace(coupon=FloatingCoupon(key))
        receive, pay = (fixed, floating) if self.notional >= 0 else (floating, fixed)
        object.__setattr__(self, "legs", ((receive, 1.0), (pay, -1.0)))
        self.validate()


@upgrade("Deposit", from_version=1)
def _deposit_v1(doc: dict) -> dict:
    doc["rate_index"] = doc.pop("index_name")
    return doc


@upgrade("Fra", from_version=1)
def _fra_v1(doc: dict) -> dict:
    doc["rate"] = doc.pop("coupon_rate")
    doc.pop("index_name")
    return doc
