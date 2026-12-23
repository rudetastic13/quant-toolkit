"""Calibration pairs products with quotes and evaluates residuals in rate units."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cached_property
from typing import Callable, ClassVar, Protocol, Sequence, runtime_checkable

import numpy as np

from quant_toolkit.finance.products import BasisSwap, Deposit, Fra, FixedFloatSwap, SofrFuture
from quant_toolkit.finance.instruments.resolver import curve_name, funding_curve_name
from quant_toolkit.finance.markets.context import MarketContext
from quant_toolkit.finance.markets.rate_generator import RateGenerator
from quant_toolkit.finance.conventions import ConventionRegistry, CurveKey, default_registry
from quant_toolkit.finance.instruments.priceable import compile_instruments
from quant_toolkit.finance.pricing.kernels import LegSpec, compile_portfolio
from quant_toolkit.finance.pricing.pricers.base import PricingProgram
from quant_toolkit.finance.pricing.pricers.futures import FuturesProgram
from quant_toolkit.finance.pricing.pricers.legs import leg_spec, projection_curve_name


class QuoteKind(IntEnum):
    """The measure a quote is expressed in — owned by the instrument, not the calibrator."""

    ParRate = 1      # swaps
    SimpleRate = 2   # deposits / FRAs (money-market simple rate)
    Yield = 3        # bonds — designed seam, no helper yet
    FuturesRate = 4  # (100 - quoted price) / 100
    ParSpread = 5    # additive spread on the quoted floating leg


@dataclass(frozen=True)
class Quote:
    """A market quote: a value in the units of its ``kind``."""

    value: float
    kind: QuoteKind


@runtime_checkable
class CalibrationInstrument(Protocol):
    """A single-quote pricer. The target ``curve`` may be one of several curve reads.

    The pillar anchors this quote. Implied and observed values use the same units.
    """

    quote: Quote
    curve: str

    @property
    def pillar_date(self) -> np.datetime64: ...

    def implied(self, market: MarketContext) -> float: ...

    def residual(self, market: MarketContext) -> float: ...


def _as_date_array(d) -> np.ndarray:
    return np.array([d.to_numpy()], dtype="datetime64[D]")


@dataclass
class DepositHelper:
    """A cash deposit whose quote is the simple money-market rate over its accrual window."""

    deposit: Deposit
    quote: Quote
    curve: str
    discount_keys: ClassVar[tuple[str, ...]] = ()

    @property
    def projection_keys(self) -> tuple[str, ...]:
        return (str(self.deposit.rate_index),)

    @property
    def pillar_date(self) -> np.datetime64:
        return np.datetime64(self.deposit.maturity.to_numpy(), "D")

    def implied(self, market: MarketContext) -> float:
        starts = _as_date_array(self.deposit.effective)
        ends = _as_date_array(self.deposit.maturity)
        return float(
            RateGenerator(market).simple_rate(
                self.curve,
                starts,
                ends,
                self.deposit.day_count_method,
            )[0]
        )

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value


@dataclass
class FraHelper:
    """A forward rate agreement whose quote is the simple forward rate over [start, end]."""

    fra: Fra
    quote: Quote
    curve: str
    discount_keys: ClassVar[tuple[str, ...]] = ()

    @property
    def projection_keys(self) -> tuple[str, ...]:
        return (str(self.fra.rate_index),)

    @property
    def pillar_date(self) -> np.datetime64:
        return np.datetime64(self.fra.maturity.to_numpy(), "D")

    def implied(self, market: MarketContext) -> float:
        starts = _as_date_array(self.fra.effective)
        ends = _as_date_array(self.fra.maturity)
        return float(
            RateGenerator(market).simple_rate(
                self.curve,
                starts,
                ends,
                self.fra.day_count_method,
            )[0]
        )

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value


class _SwapQuote:
    """Share the resolved grids between pillar discovery and strip pricing."""

    swap: FixedFloatSwap | BasisSwap

    @property
    def projection_keys(self) -> tuple[str, ...]:
        return tuple(str(leg.rate_index) for leg, _ in self.swap.legs if leg.rate_index is not None)

    @property
    def discount_keys(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(leg.discount_curve_name(self.swap.funding_id) for leg, _ in self.swap.legs))

    @cached_property
    def _specs(self) -> tuple[LegSpec, ...]:
        return tuple(
            leg_spec(leg, sign, leg.discount_curve_name(self.swap.funding_id), projection_curve_name(leg), 0)
            for leg, sign in self.swap.legs
        )

    @cached_property
    def pillar_date(self) -> np.datetime64:
        """Last payment or observation end across both legs."""
        last = max(spec.payment_schedule.payment_dates.max() for spec in self._specs)
        for spec in self._specs:
            obs = spec.observation_schedule
            if obs is not None and obs.n_obs:
                last = max(last, obs.fixing_ends.max())
        return last

    @cached_property
    def program(self) -> PricingProgram:
        """Cached pricing program for this swap quote."""
        return compile_swap_quotes([self])


def compile_swap_quotes(helpers: Sequence[_SwapQuote]) -> PricingProgram:
    """Compile both swap types in row order without regenerating schedules."""
    legs, spread_legs = [], []
    for i, helper in enumerate(helpers):
        if isinstance(helper.swap, BasisSwap):
            spread_legs.append(len(legs) + int(helper.swap.spread_on == "pay"))
        for spec in helper._specs:
            # Reindex a shallow copy without recomputing its schedule offsets.
            indexed = copy(spec)
            indexed.instrument = i
            legs.append(indexed)
    return PricingProgram(compile_portfolio(legs), spread_legs=tuple(spread_legs))


@dataclass
class SwapHelper(_SwapQuote):
    """A unit-coupon swap whose floating PV divided by its annuity gives the par rate."""

    swap: FixedFloatSwap
    quote: Quote
    curve: str
    fixed_indices: tuple[int, ...] = field(init=False, repr=False)
    floating_indices: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.fixed_indices, self.floating_indices = ((0,), (1,)) if self.swap.receive_fixed else ((1,), (0,))

    def implied(self, market: MarketContext) -> float:
        return RateGenerator(market).par_rate_from_program(
            self.program,
            fixed_legs=self.fixed_indices,
            floating_legs=self.floating_indices,
        )

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value


@dataclass
class SpreadHelper(_SwapQuote):
    """An additive basis spread with an explicit choice of curve to fit."""

    swap: BasisSwap
    quote: Quote
    curve: str

    def implied(self, market: MarketContext) -> float:
        return float(self.program.price(market, ["par_spread"]).get("par_spread")[0])

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value


@dataclass
class FuturesHelper:
    """SOFR futures quote in decimal rates. A callable adjustment reads each trial market."""

    future: SofrFuture
    quote: Quote
    curve: str
    convexity: float | Callable[[MarketContext], float] = 0.0

    @property
    def projection_keys(self) -> tuple[str, ...]:
        return (str(self.future.rate_index),)

    @property
    def discount_keys(self) -> tuple[str, ...]:
        return (funding_curve_name(self.future.currency, self.future.funding_id),)

    @cached_property
    def _program(self) -> FuturesProgram:
        return compile_instruments([self.future])

    @property
    def pillar_date(self) -> np.datetime64:
        return np.datetime64(self.future.ref_end.to_numpy(), "D")

    def convexity_adjustment(self, market: MarketContext) -> float:
        """Return the adjustment to add to the forward rate, in decimal rate units."""
        if callable(self.convexity):
            return float(self.convexity(market))
        return float(self.convexity)

    def implied(self, market: MarketContext) -> float:
        """Decimal futures rate, including the helper's adjustment exactly once."""
        return float(self._program.program.reprice(market).rate[0]) + self.convexity_adjustment(market)

    def residual(self, market: MarketContext) -> float:
        return self.implied(market) - self.quote.value

    def add_convexity_gradient(self, market: MarketContext, key: str, gradient: np.ndarray) -> None:
        """Add the adjustment sensitivity to the curve gradient in place using 0.01 bp central bumps."""
        if not callable(self.convexity):
            return
        step = 1e-6
        bump = np.zeros_like(gradient)
        for i in range(len(bump)):
            bump[i] = step
            up = self.convexity_adjustment(market.bump(key, bump))
            down = self.convexity_adjustment(market.bump(key, -bump))
            gradient[i] += (up - down) / (2 * step)
            bump[i] = 0.0

    def numba_gradient(self, market: MarketContext) -> np.ndarray:
        """Forward adjoint plus the adjustment's sensitivity to the fitted curve."""
        gradient = self._program.risk(market, self.curve).rate_gradient[0]
        self.add_convexity_gradient(market, self.curve, gradient)
        return gradient


# Templates use NaN for missing quotes. Keep the placeholder off contractual coupons.


def deposit_helper(
    *,
    rate: float,
    tenor: str | None = None,
    as_of=None,
    effective=None,
    maturity=None,
    rate_index: str = "USD.SOFR.1D",
    currency: str = "USD",
    funding_id: str = "STDCSA",
    registry: ConventionRegistry = default_registry,
) -> DepositHelper:
    dep = Deposit(
        rate=0.0 if np.isnan(rate) else rate,
        tenor=tenor,
        as_of=as_of,
        effective=effective,
        maturity=maturity,
        rate_index=rate_index,
        currency=currency,
        funding_id=funding_id,
        registry=registry,
    )
    return DepositHelper(
        deposit=dep,
        quote=Quote(float(rate), QuoteKind.SimpleRate),
        curve=str(dep.rate_index),
    )


def fra_helper(
    *,
    rate: float,
    start: str | None = None,
    end: str | None = None,
    as_of=None,
    effective=None,
    maturity=None,
    rate_index: str = "USD.SOFR.1D",
    currency: str = "USD",
    funding_id: str = "STDCSA",
    registry: ConventionRegistry = default_registry,
) -> FraHelper:
    fra = Fra(
        rate=0.0 if np.isnan(rate) else rate,
        start=start,
        end=end,
        as_of=as_of,
        effective=effective,
        maturity=maturity,
        rate_index=rate_index,
        currency=currency,
        funding_id=funding_id,
        registry=registry,
    )
    return FraHelper(
        fra=fra,
        quote=Quote(float(rate), QuoteKind.SimpleRate),
        curve=str(fra.rate_index),
    )


def swap_helper(
    *,
    rate: float,
    tenor: str = "10Y",
    as_of=None,
    effective=None,
    maturity=None,
    rate_index: str = "USD.SOFR.1D",
    currency: str = "USD",
    funding_id: str = "STDCSA",
    registry: ConventionRegistry = default_registry,
    target: str | CurveKey | None = None,
) -> SwapHelper:
    """Quote the par coupon. By default fit the projection curve."""
    swap = FixedFloatSwap(
        notional=1.0,
        rate_index=rate_index,
        fixed_rate=1.0,
        tenor=tenor,
        as_of=as_of,
        effective=effective,
        maturity=maturity,
        currency=currency,
        funding_id=funding_id,
        registry=registry,
    )
    return SwapHelper(
        swap=swap,
        quote=Quote(float(rate), QuoteKind.ParRate),
        curve=str(swap.rate_index if target is None else CurveKey.parse(target)),
    )


def spread_helper(
    *, spread: float, tenor: str = "10Y", as_of=None, effective=None, maturity=None,
    rate_index: str = "USD.UST-OTR.1D", over: str = "USD.SOFR.1D",
    currency: str = "USD", funding_id: str = "STDCSA", registry: ConventionRegistry = default_registry,
    target: str | CurveKey | None = None,
) -> SpreadHelper:
    """Receive ``rate_index`` against ``over`` plus spread. Fit either leg without reversing the quote."""
    swap = BasisSwap(
        receive_index=rate_index,
        pay_index=over,
        spread_on="pay",
        notional=1.0,
        tenor=tenor,
        as_of=as_of,
        effective=effective,
        maturity=maturity,
        currency=currency,
        funding_id=funding_id,
        registry=registry,
    )
    return SpreadHelper(
        swap=swap,
        quote=Quote(float(spread), QuoteKind.ParSpread),
        curve=str(swap.receive_leg.rate_index if target is None else CurveKey.parse(target)),
    )


def futures_helper(
    *,
    price: float,
    contract: str,
    month: str | tuple[int, int],
    as_of,
    convexity: float | Callable[[MarketContext], float] = 0.0,
    rate_index: str = "USD.SOFR.1D",
    currency: str = "USD",
    funding_id: str = "STDCSA",
) -> FuturesHelper:
    future = SofrFuture.from_contract_month(
        contract=contract,
        month=month,
        as_of=as_of,
        funding_id=funding_id,
    )
    if curve_name(currency, rate_index) != str(future.rate_index):
        raise ValueError("SOFR futures require USD.SOFR.1D")
    return FuturesHelper(
        future=future,
        quote=Quote((100.0 - float(price)) / 100.0, QuoteKind.FuturesRate),
        curve=str(future.rate_index),
        convexity=convexity,
    )

